"""Conditional output energy left after a shared ridge projection repair."""
import torch


@torch.no_grad()
def conditional_projection_energy(weight, covariance, headsize=1, ridge_relative=.01):
    """Return regularized residual and raw energies for deleting each group.

    For a shared layer, covariance must pool its actual loop invocations.
    The Schur complement measures the minimum reconstruction objective using
    one retained projection, rather than separate weights for every visit.
    """
    assert weight.ndim == 2 and covariance.shape == (weight.shape[1], weight.shape[1])
    assert weight.shape[1] % headsize == 0 and ridge_relative > 0
    with torch.autocast(weight.device.type, enabled=False):
        matrix = (covariance.float()+covariance.float().T)/2
        value = weight.float()
        ridge = ridge_relative*matrix.diagonal().mean().clamp_min(1e-6)
        regularized = matrix+ridge*torch.eye(len(matrix), device=matrix.device)
        inverse = torch.cholesky_inverse(torch.linalg.cholesky(regularized))
        if headsize == 1:
            conditional = (inverse.diagonal().reciprocal()-ridge).clamp_min(0)
            column_energy = value.square().sum(0)
            residual = column_energy*conditional
            raw = column_energy*matrix.diagonal().clamp_min(0)
        else:
            residual, raw = [], []
            for start in range(0, len(matrix), headsize):
                ids = slice(start, start+headsize)
                conditional = torch.cholesky_inverse(torch.linalg.cholesky(
                    inverse[ids, ids]))-ridge*torch.eye(headsize, device=matrix.device)
                conditional = (conditional+conditional.T)/2
                columns = value[:, ids]
                residual.append(((columns@conditional)*columns).sum().clamp_min(0))
                raw.append(((columns@matrix[ids, ids])*columns).sum().clamp_min(0))
            residual, raw = torch.stack(residual), torch.stack(raw)
        assert torch.isfinite(residual).all() and torch.isfinite(raw).all()
        return residual, raw


@torch.no_grad()
def repairability_factors(teacher, units, covariance):
    """Distribute covariance solves; expose the same factors to all ranks."""
    import torch.distributed as dist
    rank, world = dist.get_rank(), dist.get_world_size()
    local, records = {}, {}
    for index, spec in enumerate(units):
        if index % world != rank:
            continue
        residual, raw = None, None
        for name in spec['projections']:
            a, b = conditional_projection_energy(
                teacher.get_submodule(name).weight, covariance[name], spec['headsize'])
            residual = a if residual is None else residual+a
            raw = b if raw is None else raw+b
        ratio = (residual/raw.clamp_min(1e-20)).clamp(0, 1)
        local[spec['id']] = ratio
        records[spec['id']] = dict(mean=float(ratio.mean()), minimum=float(ratio.min()),
                                  maximum=float(ratio.max()), groups=len(ratio))
    dist.barrier()
    factors = {}
    for index, spec in enumerate(units):
        owner = index % world
        value = local[spec['id']] if rank == owner else torch.empty(
            spec['groups'], device='cuda', dtype=torch.float32)
        dist.broadcast(value, src=owner)
        factors[spec['id']] = value
    rows = [None]*world
    dist.all_gather_object(rows, records)
    return factors, {key: value for row in rows for key, value in row.items()}
