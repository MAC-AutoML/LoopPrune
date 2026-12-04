"""Recurrent mask sensitivity and shared ridge reconstruction for compact exports."""

import argparse
import copy
from pathlib import Path
import json
import os

from common import install

common = install()

import torch
import torch.distributed as dist

from build_cycle_initializer import projection_repair
from cycle_budget import allocate, retained_floor
from jr_support import is_shared
from model_data import NativeData
from native_states import NativeStates, teacher
from structural_compact import compact, load_compact, parameter_count


def predict(model, model_name, batch, branch):
    if model_name == 'b32':
        x, text, mask, _ = batch
        return model(torch.cat([x, x]), torch.cat([text, text]),
                     torch.cat([mask, torch.zeros_like(mask)])).float()
    values = []
    for index, (args, kwargs) in enumerate(batch['calls']):
        branch[0] = index == 0
        values.append(model(*args, **kwargs).float())
    if model_name == 'surjo':
        unconditional, conditional = values[0].chunk(2)
        return torch.cat([conditional, unconditional])
    return torch.cat(values)


def prediction_weights(prediction, model_name):
    conditional, unconditional = prediction.detach().chunk(2)
    magnitude = (conditional - unconditional).abs().mean(
        -1 if model_name == 'sdxsv3' else 1, keepdim=True)
    shape = (len(magnitude),) + (1,) * (magnitude.ndim - 1)
    low = magnitude.flatten(1).amin(1).reshape(shape)
    high = magnitude.flatten(1).amax(1).reshape(shape)
    return 1 + 2 * (magnitude - low) / (high - low + 1e-6)


class Moments:
    def __init__(self, model, case, cache, specs):
        self.name = case['model']
        self.cache = cache
        self.masks = {}
        self.coherent = {}
        self.variation = {}
        self.moments = {}
        self.mass = {}
        self.visits = {}
        self.branch = [True]
        self.hooks = []
        for spec in specs:
            key = spec['id']
            shared = is_shared(key, self.name)
            if shared and spec['kind'] == 'head':
                continue
            phases = case['loops'] if shared else 1
            self.masks[key] = torch.ones(phases, spec['groups'], device='cuda', requires_grad=True)
            self.coherent[key] = torch.zeros(spec['groups'], device='cuda')
            self.variation[key] = torch.zeros_like(self.coherent[key])
            for projection in spec['projections']:
                layer = model.get_submodule(projection)
                self.moments[projection] = torch.zeros(layer.in_features, layer.in_features, device='cuda')
                self.mass[projection] = torch.zeros((), device='cuda')
                width = spec['headsize']

                def collect(module, inputs, projection=projection, key=key, width=width):
                    x, = inputs
                    mask = self.masks[key]
                    count = self.visits.get(projection, 0)
                    self.visits[projection] = count + 1
                    self.add_features(projection, x)
                    return (x * mask[count % len(mask)].repeat_interleave(width).to(x.dtype),)

                self.hooks.append(layer.register_forward_pre_hook(collect))

    @torch.no_grad()
    def add_features(self, projection, x):
        ids = self.cache.current_ids
        with torch.autocast('cuda', enabled=False):
            if self.name == 'b32' and '.txt_' in projection:
                valid = self.cache.mask[ids]
                valid = torch.cat([valid, torch.zeros_like(valid)])
                weights = 1 + 15 * valid.flatten().float()
            elif self.name == 'sdxsv3':
                data = self.cache.data
                text = data['context_c'].shape[1]
                image = data['clean'].shape[1]
                image_tokens = torch.linspace(text, text + image - 1, min(32, image), device=x.device).long()
                positions = torch.cat([torch.arange(text, device=x.device), image_tokens,
                                       torch.arange(text + image, x.shape[1], device=x.device)])
                x = x[:, positions]
                weights = torch.ones(x.shape[:2], device=x.device)
                if self.branch[0]:
                    weights[:, :text] += 15 * data['mask_c'][ids, :text].float()
                weights = weights.flatten()
            elif self.name == 'surjo' and x.shape[1] == self.cache.data['context_c'].shape[1]:
                data = self.cache.data
                valid = torch.cat([torch.zeros_like(data['mask_u'][ids]), data['mask_c'][ids]])
                weights = 1 + 15 * valid.flatten().float()
            else:
                positions = torch.linspace(0, x.shape[1] - 1, min(32, x.shape[1]), device=x.device).long()
                x = x[:, positions]
                weights = torch.ones(x.shape[0] * x.shape[1], device=x.device)
            features = x.detach().reshape(-1, x.shape[-1]).float()
            self.moments[projection] += features.T @ (features * weights[:, None])
            self.mass[projection] += weights.sum()

    def measure(self, model, rank):
        cfg = common.SAMPLERS[self.name]['cfg']
        probes = 0
        batch_size = 4 if self.name == 'b32' else 1
        fit = list(range(rank, 256, 8))
        try:
            for offset in range(0, len(fit), batch_size):
                ids = torch.tensor(fit[offset:offset + batch_size], device='cuda')
                for index, step in enumerate(self.cache.calibration):
                    batch = self.cache.at(ids, step)
                    self.visits.clear()
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        prediction = predict(model, self.name, batch, self.branch)
                    conditional, unconditional = prediction.chunk(2)
                    guided = (unconditional + cfg * (conditional - unconditional)) / cfg
                    weight = prediction_weights(prediction, self.name)
                    weight = (weight / weight.mean()).sqrt()
                    if self.name == 'b32':
                        weight = weight / batch[3]
                    for probe in range(2):
                        seed = 615083 + rank + (offset * 4 + index) * 8 + probe * 8000
                        rng = torch.Generator(device='cuda').manual_seed(seed)
                        values = (conditional, unconditional, guided)
                        scalar = sum(value * torch.empty_like(value).bernoulli_(.5, generator=rng).mul_(2).sub_(1)
                                     for value in values)
                        loss = (scalar * weight).sum() / (3 * conditional.numel()) ** .5
                        gradients = torch.autograd.grad(loss, tuple(self.masks.values()), retain_graph=probe == 0)
                        for key, gradient in zip(self.masks, gradients):
                            self.coherent[key] += gradient.sum(0).square()
                            self.variation[key] += (gradient - gradient.mean(0)).square().sum(0)
                        probes += 1
                if rank == 0:
                    print('STRUCTURED_MASK_PROBES', self.name, probes, flush=True)
        finally:
            for hook in self.hooks:
                hook.remove()
        assert all(parameter.grad is None for parameter in model.parameters())
        for key in self.coherent:
            for value in (self.coherent[key], self.variation[key]):
                dist.all_reduce(value)
                value.div_(8 * probes)
        for projection, value in self.moments.items():
            mass = self.mass[projection]
            dist.all_reduce(value)
            dist.all_reduce(mass)
            assert mass > 0, projection
            value.div_(mass)
        return 8 * probes


@torch.no_grad()
def diagnostic(candidate, original, model_name, cache, data):
    if model_name == 'b32':
        from diagnostic import evaluate
        return evaluate(candidate, original, cache.images, cache.text, cache.mask)['score']
    cfg = common.SAMPLERS[model_name]['cfg']
    values = []
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        for index, signal in enumerate((.1, .35, .65, .9)):
            for offset in range(256, 272, 4):
                torch.manual_seed(841213 + 100 * index + offset - 256)
                ids = torch.arange(offset, offset + 4, device='cuda')
                t = torch.full((4,), signal, device='cuda')
                clean = data.data['clean'][ids].float()
                batch = data.batch(ids, t, torch.randn_like(clean))
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    target = predict(original, model_name, batch, [True])
                    error = predict(candidate, model_name, batch, [True]) - target
                ec, eu = error.chunk(2)
                eg = (eu + cfg * (ec - eu)) / cfg
                weight = prediction_weights(target, model_name)
                values.append(float(((ec.square() + eu.square() + eg.square()) * weight).mean()
                                    / (3 * weight.mean())))
    return sum(values) / len(values)


def run(case, rank):
    name = case['model']
    budget = json.loads((common.PAPER / f'references/{name}_structure.json').read_text())
    specs = budget['descriptors']
    original = teacher(name)
    assert parameter_count(original) == budget['dense_parameters']
    cache = NativeStates(name)
    statistics = Moments(original, case, cache, specs)
    probes = statistics.measure(original, rank)
    if rank != 0:
        return

    core = {spec['block'] for spec in specs if is_shared(spec['id'], name)}
    cost = {spec['id']: spec['parameters_per_unit'] for spec in specs}
    coherent = {key: value.tolist() for key, value in statistics.coherent.items()}
    dispersion = {key: value.tolist() for key, value in statistics.variation.items()}
    dense_count = budget['dense_parameters']
    floor = .50
    while floor >= .40:
        capacity = sum((spec['groups'] - retained_floor(spec, core, floor, case['loops']))
                       // spec['quantum'] * spec['quantum'] * cost[spec['id']]
                       for spec in specs if spec['id'] in coherent)
        if capacity >= round(dense_count * case['rate']):
            break
        floor = round(floor - .01, 2)
    assert floor >= .40, (name, case['rate'], capacity)
    removed, allocation = allocate(specs, coherent, dispersion, cost, dense_count,
                                   case['rate'], core, minimum_retained_fraction=floor,
                                   loop_count=case['loops'], complete_mixed_cost_budget=True)
    data = None if name == 'b32' else NativeData(name)
    scores = {}
    best_pack = None
    for variant in ('raw', 'reconstructed'):
        candidate = copy.deepcopy(original)
        if variant == 'reconstructed':
            for spec in specs:
                if not removed[spec['id']]:
                    continue
                for projection in spec['projections']:
                    layer = candidate.get_submodule(projection)
                    repaired, _ = projection_repair(layer.weight, statistics.moments[projection],
                                                     removed[spec['id']], spec['headsize'])
                    with torch.no_grad():
                        layer.weight.copy_(repaired)
        compact(candidate, specs, removed)
        candidate.bfloat16().eval()
        count = parameter_count(candidate)
        assert abs(1 - count / dense_count - case['rate']) <= .001
        scores[variant] = diagnostic(candidate, original, name, cache, data)
        if best_pack is None or scores[variant] < scores['raw']:
            best_pack = dict(model=name, config=budget['config'], loop_count=case['loops'],
                             descriptors=specs, removed=removed, dense_parameters=dense_count,
                             compact_parameters=count, state_dict={key: value.cpu() for key, value in candidate.state_dict().items()})
        del candidate

    dest = common.initializer(case)
    temporary = dest.with_suffix('.tmp')
    torch.save(best_pack, temporary)
    restored, _, _ = load_compact(temporary, require_validated=False)
    assert parameter_count(restored) == best_pack['compact_parameters']
    temporary.replace(dest)
    common.write(dest.with_suffix('.json'), dict(passed=True, case=case, optimizer_updates=0,
                 fit_prompts=256, diagnostic_prompts=16, mask_probes=probes, diagnostics=scores,
                 selected_initialization=min(scores, key=scores.get), allocation=allocation,
                 reconstruction_ridge=.01, source='released dense'))
    print('STRUCTURED_INITIALIZER_READY', dest, scores, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--case', required=True)
    case = common.case_by_id(parser.parse_args().case)
    assert case['kind'] == 'structured' and case['model'] == common.paper_ready()['active_model']
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    torch.backends.cuda.matmul.allow_tf32 = False
    dist.init_process_group('nccl')
    assert dist.get_world_size() == 8
    run(case, dist.get_rank())
    dist.barrier()
    dist.destroy_process_group()
