"""Resolve shared-core gate derivatives by invocation; pool projection moments."""
import hashlib
from pathlib import Path
import time
import torch
import torch.distributed as dist
from torch import nn
from common import FIT_IDS
from guided_jacobian import probe_loss


def calibration_schedule(fit, all_times=False):
    steps = (0, 25, 50, 75)
    return [(offset, step) for batch, offset in enumerate(range(0, len(fit), 4))
            for step in (steps if all_times else (steps[batch % 4],))]


def risk_terms(gradient):
    gradient = gradient.float()
    coherent = gradient.sum(0).square()
    dispersion = (gradient-gradient.mean(0, keepdim=True)).square().sum(0)
    return coherent, dispersion


def collect(teacher, text, masks, cache, descriptors, probes=2, all_times=False,
            conditional_valid_text_weight=None, local_hidden_risk_weight=None,
            intervention_risk_beta=None):
    started = time.monotonic()
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 8 and teacher.num_loops == 4
    if conditional_valid_text_weight is not None:
        assert conditional_valid_text_weight >= 1
        from semantic_projection_moments import collect_text_moment
    core = set(range(teacher.pre, teacher.pre+teacher.core))
    if intervention_risk_beta is not None:
        from recovery_risk import intervention_coefficients, objective_matched_terms
        risk_coefficients = intervention_coefficients(teacher.num_loops, intervention_risk_beta)
    local_risk = None
    if local_hidden_risk_weight is not None:
        assert local_hidden_risk_weight > 0
        from loop_local_risk import LoopLocalRisk
        local_risk = LoopLocalRisk()
    units = [s for s in descriptors if s['kind'] != 'head' or s['block'] not in core]
    gates = {s['id']: nn.Parameter(torch.ones(
        4 if s['block'] in core else 1, s['groups'], device='cuda')) for s in units}
    coherent = {key: torch.zeros(g.shape[1], device='cuda') for key, g in gates.items()}
    dispersion = {key: torch.zeros_like(value) for key, value in coherent.items()}
    core_gates = {s['id']: gates[s['id']] for s in units if s['block'] in core}
    hidden_energy = {key: torch.zeros_like(gate[0]) for key, gate in core_gates.items()} if local_risk else {}
    covariance, counts, visits, handles = {}, {}, {}, []
    semantic_rows, semantic_valid_rows = {}, {}
    projection_names = [name for s in units for name in s['projections']]
    assert len(projection_names) == len(set(projection_names))
    fit = list(range(rank, 256, world))
    schedule = calibration_schedule(fit, all_times)
    coverage = {i: set() for i in fit}
    total_probes = 0
    identity_exact = False
    try:
        for batch, (offset, step) in enumerate(schedule):
            ids = fit[offset:offset+4]
            for i in ids:
                assert step not in coverage[i]
                coverage[i].add(step)
            x = torch.stack([cache.parts[cache.loc[FIT_IDS[i]][0]]['states'][step]
                             [cache.loc[FIT_IDS[i]][1]] for i in ids]).cuda()
            xx, tt = torch.cat([x, x]), torch.cat([text[ids], text[ids]])
            mm = torch.cat([masks[ids], torch.zeros_like(masks[ids])])
            if batch == 0:
                with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    reference = teacher(xx, tt, mm)
                for spec in units:
                    for name in spec['projections']:
                        module = teacher.get_submodule(name)
                        covariance[name] = torch.zeros(module.weight.shape[1],
                                                       module.weight.shape[1], device='cuda')
                        counts[name] = torch.zeros((), device='cuda')
                        if conditional_valid_text_weight is not None and '.txt_' in name:
                            semantic_rows[name] = torch.zeros((), device='cuda')
                            semantic_valid_rows[name] = torch.zeros((), device='cuda')
                        visits[name] = 0
                        def hook(module, args, spec=spec, name=name):
                            value = args[0]
                            local = local_risk is not None and local_risk.active_phase is not None
                            phase = local_risk.active_phase if local else visits[name]
                            if local:
                                assert spec['block'] in core
                            else:
                                visits[name] += 1
                            assert phase < gates[spec['id']].shape[0], (name, phase)
                            if not local:
                                with torch.no_grad(), torch.autocast('cuda', enabled=False):
                                    if name in semantic_rows:
                                        moment, mass, rows, valid_rows = collect_text_moment(
                                            value, mm.bool(), conditional_valid_text_weight)
                                        covariance[name].add_(moment)
                                        counts[name].add_(mass)
                                        semantic_rows[name].add_(rows)
                                        semantic_valid_rows[name].add_(valid_rows)
                                    else:
                                        positions = torch.linspace(0, value.shape[1]-1,
                                            min(32, value.shape[1]), device=value.device).long()
                                        features = value[:, positions].reshape(-1, value.shape[-1]).float()
                                        covariance[name].add_(features.T @ features)
                                        counts[name].add_(len(features))
                            gate = gates[spec['id']][phase].repeat_interleave(spec['headsize'])
                            assert len(gate) == value.shape[-1]
                            return (value * gate.to(value.dtype),)
                        handles.append(module.register_forward_pre_hook(hook))
                if local_risk:
                    handles.append(local_risk.attach(teacher))
            for name in visits:
                visits[name] = 0
            if local_risk:
                local_risk.begin_batch()
            with torch.enable_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                prediction = teacher(xx, tt, mm)
                conditional, unconditional = prediction.float().chunk(2)
                delta = (conditional-unconditional).abs().mean(1, keepdim=True)
                lo = delta.flatten(1).amin(1)[:, None, None, None]
                hi = delta.flatten(1).amax(1)[:, None, None, None]
                spatial = (1+2*(delta-lo)/(hi-lo+1e-6)).detach()
                scale = prediction.new_full((len(ids), 1, 1, 1), max(1-step/100, .05))
                if batch == 0:
                    assert torch.equal(reference, prediction.detach())
                    identity_exact = True
                    del reference
                for probe in range(probes):
                    generator = torch.Generator('cuda').manual_seed(
                        615083+rank+batch*world+probe*world*1000)
                    loss = probe_loss(prediction, scale, spatial, generator=generator)
                    gradients = torch.autograd.grad(loss, list(gates.values()),
                        retain_graph=probe < probes-1, allow_unused=True)
                    for key, gradient in zip(gates, gradients):
                        if gradient is None:
                            continue
                        assert torch.isfinite(gradient).all(), key
                        if intervention_risk_beta is not None and key in core_gates:
                            a, b = objective_matched_terms(gradient, intervention_risk_beta)
                        else:
                            a, b = risk_terms(gradient)
                        coherent[key].add_(a.detach())
                        dispersion[key].add_(b.detach())
                    total_probes += 1
            for spec in units:
                for name in spec['projections']:
                    assert visits[name] == gates[spec['id']].shape[0]
            del prediction, conditional, unconditional, loss, gradients
            if local_risk:
                with torch.enable_grad(), torch.autocast('cuda', dtype=torch.bfloat16):
                    local_scores = local_risk.score(teacher, core_gates, probes,
                                                   716149+rank+batch*world)
                for key, value in local_scores.items():
                    hidden_energy[key].add_(value)
                    coherent[key].add_(local_hidden_risk_weight * value)
                for spec in units:
                    for name in spec['projections']:
                        assert visits[name] == gates[spec['id']].shape[0]
            if rank == 0:
                print('CYCLE_CALIBRATION', batch+1, total_probes,
                      time.monotonic()-started, flush=True)
    finally:
        for handle in handles:
            handle.remove()
    assert all(p.grad is None for p in teacher.parameters())
    expected_times = 4 if all_times else 1
    assert all(len(times) == expected_times for times in coverage.values())
    assert total_probes == len(schedule) * probes
    for values in [coherent, dispersion, hidden_energy]:
        for value in values.values():
            dist.all_reduce(value)
            value.div_(world*total_probes)
    for name, value in covariance.items():
        dist.all_reduce(value)
        dist.all_reduce(counts[name])
        value.div_(counts[name])
        assert torch.isfinite(value).all()
    for values in [semantic_rows, semantic_valid_rows]:
        for value in values.values():
            dist.all_reduce(value)
    report = dict(fit_prompts=256, diagnostic_calibration_prompts=0,
                  native_calibration_steps=[0, 25, 50, 75],
                  probes_per_minibatch=probes, global_gradient_probes=world*total_probes,
                  all_calibration_times_per_prompt=all_times,
                  global_prompt_time_pairs=world*sum(map(len, coverage.values())),
                  minimum_times_per_prompt=min(map(len, coverage.values())),
                  maximum_times_per_prompt=max(map(len, coverage.values())),
                  global_unique_prompt_counts_per_time={str(step):world*sum(step in times for times in coverage.values())
                                                       for step in (0, 25, 50, 75)},
                  dense_identity_forward_exact=identity_exact, teacher_frozen=True,
                  coherent_term='square of the sum of invocation gradients',
                  dispersion_term='sum of squared invocation deviations from their mean',
                  projection_fit_rows={name: int(semantic_rows.get(name, value))
                                       for name, value in counts.items()},
                  seconds=time.monotonic()-started)
    if conditional_valid_text_weight is not None:
        report.update(semantic_text_projection_covariance_enabled=True,
                      conditional_valid_text_covariance_weight=conditional_valid_text_weight,
                      text_projection_covariance_all_tokens=True,
                      global_fit_valid_text_tokens=int(masks[:256].bool().sum()),
                      semantic_projection_valid_conditional_rows={name: int(value)
                                                                for name, value in semantic_valid_rows.items()},
                      projection_fit_weight_mass={name: float(value) for name, value in counts.items()},
                      semantic_projection_source_sha256=hashlib.sha256(
                          Path(__file__).with_name('semantic_projection_moments.py').read_bytes()).hexdigest())
    if local_risk:
        assert local_risk.forward_phase_calls == [len(schedule)] * 4
        assert local_risk.probe_phase_calls == [len(schedule) * probes] * 4
        report.update(pruning_local_hidden_risk_weight=local_hidden_risk_weight,
                      local_hidden_forward_phase_calls_local=local_risk.forward_phase_calls,
                      local_hidden_probe_phase_calls_local=local_risk.probe_phase_calls,
                      global_local_hidden_core_forwards=world*sum(local_risk.forward_phase_calls),
                      global_local_hidden_gradient_probes=world*sum(local_risk.probe_phase_calls),
                      local_hidden_prefix_detached=True,
                      local_hidden_covariance_collection_disabled=True,
                      local_hidden_source_sha256=hashlib.sha256(Path(__file__).with_name('loop_local_risk.py').read_bytes()).hexdigest(),
                      allocation_risk_expression='guided coherent + dispersion_weight*guided dispersion + hidden_weight*mean_phase local hidden Jacobian energy',
                      coherent_term='guided square of summed invocation gradients plus weighted mean-phase local hidden energy',
                      local_hidden_risk_per_unit={key: dict(unweighted_energy=float(value.sum()),
                          fraction_of_augmented_coherent_risk=float(local_hidden_risk_weight*value.sum()/coherent[key].sum().clamp_min(1e-30)))
                          for key, value in hidden_energy.items()})
    if intervention_risk_beta is not None:
        report.update(recovery_objective_matched_pruning=True,
                      intervention_risk_beta=intervention_risk_beta,
                      core_coherent_coefficient=risk_coefficients[0],
                      core_dispersion_coefficient=risk_coefficients[1],
                      noncore_coherent_coefficient=1.,
                      objective_risk_source_sha256=hashlib.sha256(
                          Path(__file__).with_name('recovery_risk.py').read_bytes()).hexdigest(),
                      allocation_risk_expression='Core: (1+beta/L^2)*A + (beta/L)*D + hidden_weight*mean_phase local hidden energy; noncore: A',
                      risk_approximation_scope='Diagonal relaxed-gate curvature at dense identity with detached counterfactual entrances and fixed teacher suffix; finite masks, projection refit and optimizer dynamics are not exact')
    return coherent, dispersion, covariance, report
