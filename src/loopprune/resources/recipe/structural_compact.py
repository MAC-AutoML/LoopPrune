"""Compatibility interface for physical model export."""
import torch
from jr_common import ROOT
from loopprune.exports import compact, parameter_count, construct_cpu as _construct, load_compact as _load


def construct_cpu(model, config):
    return _construct(model, config, ROOT)


def load_compact(path, device="cuda", dtype=torch.bfloat16, require_validated=True):
    return _load(path, ROOT, device=device, dtype=dtype)


@torch.no_grad()
def zero_projection_reference(model, specs, removed):
    """Full-width numerical reference: dropped components contribute zero."""
    for spec in specs:
        columns = [j*spec['headsize']+k for j in removed[spec['id']] for k in range(spec['headsize'])]
        for name in spec['projections']:
            layer = model.get_submodule(name)
            index = torch.tensor(columns,dtype=torch.long,device=layer.weight.device)
            layer.weight.index_fill_(1,index,0)
    return model
