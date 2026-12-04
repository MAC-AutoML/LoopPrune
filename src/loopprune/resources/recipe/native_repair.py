"""Native BF16 computation with FP32 recovery master weights."""
import os
import torch
from torch import nn
from torch.nn.utils import parametrize
from jr_common import OUT, ROOT

DATA = OUT / "data"

def init():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


class MasterWeight(nn.Module):
    def __init__(self, weight):
        super().__init__()
        self.master = nn.Parameter(weight.detach().float().clone())

    def forward(self, weight):
        return self.master.to(weight.dtype)


def attach_masters(model, sample):
    used, handles = set(), []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(lambda m,a,o,n=name: used.add(n)))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        reference = model(*sample)
    for h in handles:
        h.remove()
    modules, parameters = [], []
    for name in sorted(used):
        module = model.get_submodule(name)
        wrapper = MasterWeight(module.weight)
        parametrize.register_parametrization(module, "weight", wrapper)
        modules.append(module)
        parameters.append(wrapper.master)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        observed = model(*sample)
    assert torch.equal(reference, observed), "FP32 master initialization must preserve BF16 execution"
    return modules, parameters, sorted(used)
