"""Fresh dense-to-compact pruning with cycle-resolved sensitivity and repair."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import time
from common import install, FIT_IDS, DIAGNOSTIC_IDS
common = install()


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def projection_repair(weight, covariance, removed, headsize, ridge_relative=.01):
    import torch
    gone = torch.tensor([i*headsize+j for i in removed for j in range(headsize)],
                        device=weight.device, dtype=torch.long)
    retained = torch.ones(weight.shape[1], device=weight.device, dtype=torch.bool)
    retained[gone] = False
    kept = retained.nonzero().flatten()
    kk = covariance[kept][:, kept]
    kr = covariance[kept][:, gone]
    ridge = ridge_relative * kk.diagonal().mean().clamp_min(1e-6)
    regularized = (kk+kk.T)/2 + ridge*torch.eye(len(kept), device=weight.device)
    transform = torch.cholesky_solve(kr, torch.linalg.cholesky(regularized))
    previous = weight.float()
    missing = previous[:, gone]
    correction = missing @ transform.T
    updated = previous.clone()
    updated[:, kept] += correction
    energy = ((missing @ covariance[gone][:, gone])*missing).sum()
    cross = ((correction @ kr)*missing).sum()
    fitted = ((correction @ kk)*correction).sum()
    report = dict(retained_features=len(kept), removed_features=len(gone),
                  relative_reconstruction_error=float(
                      (energy-2*cross+fitted).clamp_min(0)/energy.clamp_min(1e-20)),
                  ridge_relative=ridge_relative)
    assert torch.isfinite(updated).all()
    return updated, report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', required=True)
    case = common.case_by_id(parser.parse_args().case)
    assert case['method'] == 'ours' and case['model'] == 'b16'
    assert case['initializer_kind'] == 'cycle_resolved_global_dense'
    assert case['fit_prompts'] == 256 and case['validation_prompts'] == 16
    dest = common.initializer(case)
    metadata = dest.with_suffix('.json')
    if dest.exists() or metadata.exists():
        assert dest.exists() and metadata.exists()
        previous = json.loads(metadata.read_text())
        assert previous['passed'] and previous['case'] == case
        assert previous['initializer_sha256'] == digest(dest)
        assert previous['source_sha256'] == digest(__file__)
        print('EXISTING_CYCLE_INITIALIZER', case['id'], flush=True)
        return

    import torch
    import torch.distributed as dist
    from looped_dit.pipeline import load_model
    from structural_compact import compact, load_compact, parameter_count
    from native_windows import NativeWindows
    from recurrent_budget import unit_cost
    from cycle_calibration import collect
    from cycle_budget import allocate
    from diagnostic import evaluate

    local = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group('nccl')
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 8
    started = time.monotonic()
    teacher_path = common.ROOT/'checkpoints/Looped-DiT-B16/looped-dit-b16.pt'
    teacher, _ = load_model(teacher_path, torch.device('cuda'))
    teacher.eval().requires_grad_(False)
    schema_path = (common.PAPER/case['schema_initializer_relative']).resolve()
    schema = torch.load(schema_path, map_location='cpu', weights_only=True, mmap=True)
    descriptors = schema['descriptors']
    dense_count = parameter_count(teacher)
    assert dense_count == schema['dense_parameters']
    data = torch.load(common.OUT/'data/encoded.pt', map_location='cpu', weights_only=True)
    cohort = FIT_IDS + DIAGNOSTIC_IDS
    text, masks = data['text'][cohort].cuda(), data['mask'][cohort].cuda()
    cache = NativeWindows()
    local_hidden_weight = case.get('pruning_hidden_risk_weight')
    if local_hidden_weight is not None:
        assert local_hidden_weight == case.get('loop_hidden_matching_weight') > 0
    objective_beta = None
    if case.get('pruning_recovery_objective_matched'):
        assert case['variant'] == 'original' and case.get('native_window_weight', 0) == 0
        assert not any(case.get(name, 0) for name in ('loop_relation_matching_weight', 'loop_prefix_matching_weight', 'loop_state_smoothing_weight'))
        assert local_hidden_weight == case.get('loop_hidden_matching_weight') == .25
        assert case.get('cycle_dispersion_weight', 1.) == 1.
        assert case.get('preloop_risk_multiplier') == 1.
        objective_beta = case.get('intervention_beta', .25)
        assert objective_beta > 0
    coherent, dispersion, covariance, calibration = collect(
        teacher, text, masks, cache, descriptors,
        all_times=case.get('cycle_calibration_all_times', False),
        conditional_valid_text_weight=case.get('conditional_valid_text_covariance_weight'),
        local_hidden_risk_weight=local_hidden_weight,
        intervention_risk_beta=objective_beta)
    conditioning = None
    if case.get('recovery_aware_allocation'):
        from recovery_aware_risk import repairability_factors
        eligible = [spec for spec in descriptors if spec['id'] in coherent]
        factors, conditioning = repairability_factors(teacher, eligible, covariance)
        for key, factor in factors.items():
            coherent[key].mul_(factor)
            dispersion[key].mul_(factor)
    costs = {s['id']: unit_cost(teacher, s) for s in descriptors}
    core = set(range(teacher.pre, teacher.pre+teacher.core))
    compute_costs, minimum_removed_flops, compute_reference = None, None, None
    if case.get('maximum_retained_flops_fraction') is not None:
        from cycle_compute_budget import group_flops
        reference_path = common.OUT / case['dense_flops_reference_relative']
        reference = json.loads(reference_path.read_text())
        assert reference['passed'] and reference['model'] == 'b16' and reference['loop_count'] == teacher.num_loops
        compute_costs = group_flops(descriptors, reference['dense'], core,
            teacher.num_loops, teacher.grid**2, int(text.shape[1]),
            teacher.blocks[0].head_dim)
        minimum_removed_flops = reference['dense']['total_flops'] * (1 - case['maximum_retained_flops_fraction'])
        compute_reference = dict(path=str(reference_path), sha256=digest(reference_path),
            dense_flops=reference['dense']['total_flops'],
            maximum_retained_fraction=case['maximum_retained_flops_fraction'],
            per_group_removed_flops=compute_costs)
    message = [None]
    if rank == 0:
        score_a = {k: v.cpu().tolist() for k, v in coherent.items()}
        score_b = {k: v.cpu().tolist() for k, v in dispersion.items()}
        message[0] = allocate(descriptors, score_a, score_b, costs, dense_count,
            case['rate'], core, case.get('cycle_dispersion_weight', 1.),
            case.get('minimum_retained_fraction', .5), teacher.num_loops,
            case.get('loop_exposure_caps', False), compute_costs, minimum_removed_flops,
            preloop_risk_multiplier=case.get('preloop_risk_multiplier'))
    dist.broadcast_object_list(message, src=0)
    removed, allocation = message[0]
    expected_count = dense_count-allocation['allocated_removed_parameters']
    assert abs(1-expected_count/dense_count-case['rate']) < .001
    jobs = [(spec, name) for spec in descriptors if removed[spec['id']]
            for name in spec['projections']]
    repaired, records = {}, {}
    for index, (spec, name) in enumerate(jobs):
        if index % world != rank:
            continue
        repaired[name], records[name] = projection_repair(
            teacher.get_submodule(name).weight, covariance[name],
            removed[spec['id']], spec['headsize'])
    dist.barrier()
    student = copy.deepcopy(teacher) if rank == 0 else None
    gathered = [None]*world
    dist.all_gather_object(gathered, records)
    all_records = {k: v for part in gathered for k, v in part.items()}
    for index, (spec, name) in enumerate(jobs):
        owner = index % world
        weight = repaired[name] if rank == owner else torch.empty_like(
            teacher.get_submodule(name).weight, dtype=torch.float32)
        dist.broadcast(weight, src=owner)
        if rank == 0:
            with torch.no_grad():
                student.get_submodule(name).weight.copy_(weight)
    del repaired, covariance, cache
    if rank == 0:
        raw = copy.deepcopy(teacher)
        compact(raw, descriptors, removed)
        compact(student, descriptors, removed)
        assert parameter_count(raw) == parameter_count(student) == expected_count
        replay = torch.load(common.OUT/'data/replay.pt', map_location='cpu', weights_only=True)
        images = replay[cohort].cuda()
        raw_grid = evaluate(raw, teacher, images, text, masks)
        repaired_grid = evaluate(student, teacher, images, text, masks)
        use_repair = repaired_grid['score'] < raw_grid['score']
        selected = student if use_repair else raw
        pack = {key: copy.deepcopy(value) for key, value in schema.items()
                if key not in {'state_dict', 'removed', 'compact_parameters'}}
        pack.update(removed=removed, compact_parameters=expected_count,
                    state_dict={name: value.detach().cpu()
                                for name, value in selected.state_dict().items()})
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix('.tmp')
        torch.save(pack, tmp)
        tmp.replace(dest)
        reloaded, _, _ = load_compact(dest, device='cuda', require_validated=False)
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
            sample = (images[256:258].float(), text[256:258], masks[256:258])
            assert torch.equal(selected(*sample), reloaded(*sample))
        layout = [dict(id=s['id'], block=s['block'], kind=s['kind'],
                       groups=s['groups'], removed=len(removed[s['id']]),
                       kept=s['groups']-len(removed[s['id']]),
                       parameters_per_group=costs[s['id']]) for s in descriptors]
        torch.cuda.synchronize()
        report = dict(passed=True, case=case, created_at=time.time(),
                      initializer_kind=case['initializer_kind'], optimizer_updates=0,
                      initialized_from_dense_teacher=True,
                      trained_baseline_weights_or_masks_used=False,
                      schema_template=str(schema_path), schema_sha256=digest(schema_path),
                      teacher_checkpoint=str(teacher_path), teacher_sha256=digest(teacher_path),
                      source_sha256=digest(__file__),
                      calibration_source_sha256=digest(Path(__file__).with_name('cycle_calibration.py')),
                      allocator_source_sha256=digest(Path(__file__).with_name('cycle_budget.py')),
                      initializer_sha256=digest(dest), dense_parameters=dense_count,
                      compact_parameters=expected_count,
                      parameter_pruning_rate=1-expected_count/dense_count,
                      fit_prompts=256, validation_prompts=16, loop_count=4,
                      calibration=calibration, allocation=allocation, layout=layout,
                      compute_budget_reference=compute_reference,
                      compute_allocator_source_sha256=digest(Path(__file__).with_name('cycle_compute_budget.py')) if compute_reference is not None else None,
                      recovery_aware_allocation=bool(case.get('recovery_aware_allocation')),
                      repairability_factors=conditioning,
                      repairability_ridge_reference='full_covariance_diagonal' if conditioning is not None else None,
                      conditioning_source_sha256=digest(Path(__file__).with_name('recovery_aware_risk.py')) if conditioning is not None else None,
                      projection_reconstruction=all_records,
                      uncompensated_reserved_grid=raw_grid,
                      compensated_reserved_grid=repaired_grid,
                      projection_compensation_selected=use_repair,
                      bf16_reload_exact=True, preparation_seconds=time.monotonic()-started)
        common.write(metadata, report)
        print('CYCLE_INITIALIZER_COMPLETE', case['id'], expected_count,
              report['preparation_seconds'], use_repair, flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == '__main__':
    main()
