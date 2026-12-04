"""Export and load physical compact denoisers or exact sparse weights."""

from pathlib import Path
import sys

import torch
from torch import nn

def parameter_count(model):
    return sum(p.numel() for p in model.parameters())


@torch.no_grad()
def compact(model, specs, removed):
    """All linear input/output slices are disjoint across these descriptors."""
    for spec in specs:
        gone = sorted(removed[spec['id']])
        assert len(gone) == len(set(gone)) and all(0 <= j < spec['groups'] for j in gone)
        gone_set = set(gone)
        keep = [j for j in range(spec['groups']) if j not in gone_set]
        assert keep
        for part in spec['layers']:
            layer = model.get_submodule(part['layer'])
            axis, width, pieces = part['axis'], part['width'], part['pieces']
            assert isinstance(layer, nn.Linear)
            assert layer.weight.shape[axis] == spec['groups']*width*pieces
            indices = [piece*spec['groups']*width+j*width+k
                       for piece in range(pieces) for j in keep for k in range(width)]
            index = torch.tensor(indices, dtype=torch.long, device=layer.weight.device)
            layer.weight = nn.Parameter(layer.weight.index_select(axis,index).contiguous(), requires_grad=False)
            if axis == 0 and layer.bias is not None:
                layer.bias = nn.Parameter(layer.bias.index_select(0,index).contiguous(), requires_grad=False)
            layer.out_features, layer.in_features = layer.weight.shape
        if spec['kind'] == 'head':
            if spec['id'].endswith('.heads'):
                block = model.get_submodule(spec['id'].rsplit('.',1)[0])
                assert block.num_heads == spec['groups']
                block.num_heads = len(keep)
            else:
                block = model.get_submodule(spec['id'])
                assert block.heads == spec['groups']
                if hasattr(block,'kvheads'):
                    assert block.kvheads == spec['groups'], 'Grouped-query attention requires a different dependency map'
                    block.kvheads = len(keep)
                    block.gqa = False
                block.heads = len(keep)
    return model


def construct_cpu(name, config, assets):
    if name in ('b16','b32'):
        from looped_dit.config import TrainConfig
        from looped_dit.model import LoopedMMDiT
        cfg=TrainConfig.from_dict(config)
        return LoopedMMDiT(**cfg.model_kwargs()),cfg
    folder=Path(assets)/'checkpoints'/('sdxsv3' if name=='sdxsv3' else 'Surjo-Image-Preview')
    sys.path.insert(0,str(folder))
    if name=='sdxsv3':
        from transformer_sdxsv3 import SDXSv3Transformer
        return SDXSv3Transformer.from_config(config),config
    from modeling_surjo_image_preview import SurjoImagePreviewDiT
    return SurjoImagePreviewDiT.from_config(config),config



def load_compact(path, assets, device="cuda", dtype=torch.bfloat16):
    pack = torch.load(path, map_location="cpu", weights_only=True)
    model, cfg = construct_cpu(pack["model"], pack["config"], assets)
    compact(model, pack["descriptors"], pack["removed"])
    if parameter_count(model) != pack["compact_parameters"]:
        raise ValueError("Checkpoint descriptors do not match the recorded physical parameter count.")
    model.load_state_dict(pack["state_dict"], strict=True, assign=True)
    if pack["model"] in ("b16", "b32") and model.num_loops != 4:
        raise ValueError("Looped-DiT exports must retain four recurrent positions.")
    return model.to(device=device, dtype=dtype).eval().requires_grad_(False), cfg, pack


def load_sparse(model, pack):
    if "state_dict" not in pack:
        raise ValueError("Expected an exported LoopPrune state_dict.")
    model.load_state_dict(pack["state_dict"], strict=True)
    if "masks" in pack:
        for name, mask in pack["masks"].items():
            weight = model.get_submodule(name.removesuffix(".weight")).weight
            if weight.shape != mask.shape:
                raise ValueError(f"Sparse mask shape mismatch for {name}.")
            with torch.no_grad():
                weight.mul_(mask.to(device=weight.device, dtype=weight.dtype))
    return model.eval().requires_grad_(False)
