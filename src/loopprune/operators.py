"""Optional exact sparsity layouts for the portable PyTorch runtime."""

from torch import nn
import torch
from torch.nn import functional as F


class SparseLinear(nn.Module):
    def __init__(self, weight, original):
        super().__init__()
        self.register_buffer("weight", weight)
        self.register_buffer("bias", original.bias)
        self.in_features = original.in_features
        self.out_features = original.out_features

    def forward(self, features):
        if self.weight.layout == torch.sparse_csr:
            matrix = features.reshape(-1, self.in_features)
            value = torch.sparse.mm(self.weight, matrix.t()).t()
            if self.bias is not None:
                value = value + self.bias
            return value.reshape(*features.shape[:-1], self.out_features)
        return F.linear(features, self.weight, self.bias)


@torch.no_grad()
def _install(model, checkpoint, conversion, semi=False):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    masks = payload.get("masks")
    if not masks:
        raise ValueError("This kernel needs the exact sparse masks saved by LoopPrune.")
    replacements = []
    for key, mask in masks.items():
        name = key.removesuffix(".weight")
        layer = model.get_submodule(name)
        if not isinstance(layer, nn.Linear) or layer.weight.shape != mask.shape:
            raise ValueError(f"Invalid target projection {name}.")
        if semi:
            if mask.shape[-1] % 4 or not (mask.reshape(*mask.shape[:-1], -1, 4).sum(-1) == 2).all():
                raise ValueError(f"The mask of {name} is not an exact 2:4 pattern.")
        new = SparseLinear(conversion(layer.weight.detach().contiguous()), layer)
        parent, _, child = name.rpartition(".")
        replacements.append((model.get_submodule(parent), child, new))
    for parent, child, layer in replacements:
        setattr(parent, child, layer)
    return len(replacements)


def install_semistructured(model, checkpoint):
    from torch.sparse import to_sparse_semi_structured, SparseSemiStructuredTensor

    SparseSemiStructuredTensor._FORCE_CUTLASS = False
    return _install(model, checkpoint, to_sparse_semi_structured, semi=True)


def install_csr(model, checkpoint):
    return _install(model, checkpoint, lambda weight: weight.to_sparse_csr())
