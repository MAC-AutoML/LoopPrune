"""Match parameter and executed-loop matmul budgets during mask allocation."""


def group_flops(descriptors, dense_profile, core_blocks, loop_count,
                image_tokens, text_tokens, head_dim, batch_size=1):
    linear = dense_profile['linear_module_flops']
    result = {}
    for spec in descriptors:
        flops = sum(linear.get('LoopedMMDiT.' + part['layer'], 0)
                    for part in spec['layers']) / spec['groups']
        if spec['kind'] == 'head':
            visits = loop_count if spec['block'] in core_blocks else 1
            flops += 4 * batch_size * (image_tokens + text_tokens)**2 * head_dim * visits
        result[spec['id']] = flops
    return result


def select(candidates, target_parameters, maximum_parameters, flop_costs,
           minimum_removed_flops):
    """Use a scalar dual price; every trial retains the same parameter budget."""
    mean_risk = sum(row[0] * row[3] for row in candidates) / sum(row[3] for row in candidates)
    mean_compute = sum(flop_costs[key] * len(ids) for _, key, ids, _ in candidates) / sum(row[3] for row in candidates)
    assert mean_compute > 0

    def trial(price):
        ordered = sorted(candidates, key=lambda row: (
            row[0] / max(mean_risk, 1e-30)
            - price * flop_costs[row[1]] * len(row[2]) / row[3] / mean_compute,
            row[1], row[2]))
        chosen, parameters, flops, risk = [], 0, 0., 0.
        for row in ordered:
            if parameters >= target_parameters:
                break
            if parameters + row[3] > maximum_parameters:
                continue
            chosen.append(row)
            parameters += row[3]
            flops += flop_costs[row[1]] * len(row[2])
            risk += row[0] * row[3]
        assert target_parameters <= parameters <= maximum_parameters
        return chosen, flops, risk

    chosen, flops, risk = trial(0.)
    if flops >= minimum_removed_flops:
        return chosen, dict(dual_price=0., predicted_removed_flops=flops,
                            selected_risk=risk, allocation_trials=1)
    low, high, attempts = 0., 1., 1
    while True:
        candidate, saved, loss = trial(high)
        attempts += 1
        if saved >= minimum_removed_flops:
            best = (candidate, saved, loss, high)
            break
        high *= 2
        assert high <= 2**30, 'Requested compute budget is infeasible'
    for _ in range(30):
        price = (low + high) / 2
        candidate, saved, loss = trial(price)
        attempts += 1
        if saved >= minimum_removed_flops:
            high = price
            if loss < best[2]:
                best = (candidate, saved, loss, price)
        else:
            low = price
    chosen, flops, risk, price = best
    return chosen, dict(dual_price=price, predicted_removed_flops=flops,
                        selected_risk=risk, allocation_trials=attempts)
