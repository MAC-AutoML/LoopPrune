"""Allocate a parameter budget using coherent and per-visit gate risk."""
from itertools import accumulate
import math


def retained_floor(spec, core_blocks, minimum_retained_fraction, loop_count,
                   loop_exposure_caps=False):
    if spec['kind'] == 'head' and spec['block'] in core_blocks:
        return spec['groups']
    width = 8 if spec['kind'] == 'channel' else 1
    fraction = minimum_retained_fraction
    if loop_exposure_caps:
        exposure = (loop_count + 1 if spec['block'] < min(core_blocks)
                    else loop_count if spec['block'] in core_blocks else 1)
        fraction = 1 - (1 - fraction) / exposure
    return min(spec['groups'], math.ceil(spec['groups'] * fraction / width) * width)


def allocate(descriptors, coherent, dispersion, costs, dense_parameters, rate,
             core_blocks, dispersion_weight=1., minimum_retained_fraction=.5,
             loop_count=4, loop_exposure_caps=False, flop_costs=None,
             minimum_removed_flops=None, preloop_risk_multiplier=None,
             complete_mixed_cost_budget=False):
    assert 0 < rate < .5 and dispersion_weight >= 0
    assert 0 < minimum_retained_fraction <= 1
    assert core_blocks and loop_count >= 1
    preloop_weight = loop_count if preloop_risk_multiplier is None else preloop_risk_multiplier
    assert math.isfinite(preloop_weight) and preloop_weight >= 0
    removed = {s['id']: [] for s in descriptors}
    floors = {s['id']: retained_floor(s, core_blocks, minimum_retained_fraction,
                                    loop_count, loop_exposure_caps)
              for s in descriptors}
    candidates = []
    for spec in descriptors:
        key, groups = spec['id'], spec['groups']
        if spec['kind'] == 'head' and spec['block'] in core_blocks:
            continue
        width = 8 if spec['kind'] == 'channel' else 1
        retained = floors[key]
        role_weight = preloop_weight if spec['block'] < min(core_blocks) else 1
        scores = [role_weight * (a + dispersion_weight * b)
                  for a, b in zip(coherent[key], dispersion[key])]
        assert len(scores) == groups and all(math.isfinite(s) and s >= 0 for s in scores)
        order = sorted(range(groups), key=lambda i: (scores[i], i))
        for start in range(0, groups-retained, width):
            ids = order[start:start+width]
            cost = costs[key] * len(ids)
            candidates.append((sum(scores[i] for i in ids)/cost, key, ids, cost))
    target = round(dense_parameters * rate)
    assert candidates, 'No removable groups within retained capacity floors'
    assert sum(row[3] for row in candidates) >= target, 'Budget infeasible with retained capacity floors'
    smallest = min(row[3] for row in candidates)
    maximum = target + smallest - 1
    compute_allocation = None
    ordered = sorted(candidates)
    if flop_costs is not None:
        from cycle_compute_budget import select
        assert minimum_removed_flops is not None and minimum_removed_flops > 0
        ordered, compute_allocation = select(candidates, target, maximum,
                                             flop_costs, minimum_removed_flops)
    charged = 0
    for score, key, ids, cost in ordered:
        if charged >= target:
            break
        if charged + cost > maximum:
            continue
        removed[key].extend(ids)
        charged += cost
    if charged < target and complete_mixed_cost_budget:
        assert flop_costs is None
        selected, charged = complete_budget(ordered, target, maximum)
        removed = {s['id']: [] for s in descriptors}
        for _, key, ids, _ in selected:
            removed[key].extend(ids)
    assert target <= charged <= maximum
    for spec in descriptors:
        ids = removed[spec['id']]
        ids.sort()
        assert len(ids) == len(set(ids))
        assert spec['groups']-len(ids) >= spec['groups']*minimum_retained_fraction
        assert spec['groups']-len(ids) >= floors[spec['id']]
        if spec['kind'] == 'channel':
            assert len(ids) % 8 == 0
        if spec['kind'] == 'head' and spec['block'] in core_blocks:
            assert not ids
    return removed, dict(target_removed_parameters=target,
                         allocated_removed_parameters=charged,
                         overshoot_parameters=charged-target,
                         minimum_retained_fraction=minimum_retained_fraction,
                         dispersion_weight=dispersion_weight,
                         preloop_risk_multiplier=preloop_weight,
                         loop_exposure_caps=loop_exposure_caps,
                         retained_group_floors=floors,
                         compute_allocation=compute_allocation,
                         protected_repeated_attention=True)


def complete_budget(ordered, target, maximum):
    """Find the lowest-saliency feasible prefixes for two uniform unit costs."""
    channel_cost, head_cost = sorted({candidate[3] for candidate in ordered})
    channels = [row for row in ordered if row[3] == channel_cost]
    heads = [row for row in ordered if row[3] == head_cost]
    channel_loss = list(accumulate((row[0] * channel_cost for row in channels), initial=0.0))
    head_loss = list(accumulate((row[0] * head_cost for row in heads), initial=0.0))
    feasible = []
    for head_count, loss in enumerate(head_loss):
        remaining = target - head_count * head_cost
        channel_count = max(0, (remaining + channel_cost - 1) // channel_cost)
        charged = head_count * head_cost + channel_count * channel_cost
        if channel_count <= len(channels) and target <= charged <= maximum:
            feasible.append((loss + channel_loss[channel_count], charged, head_count, channel_count))
    assert feasible, 'Mixed-cost allocation cannot reach the target within one channel group'
    _, charged, head_count, channel_count = min(feasible)
    return channels[:channel_count] + heads[:head_count], charged
