"""Weighted text moments covering every valid conditional token and CFG branch."""
import torch


@torch.no_grad()
def collect_text_moment(value, conditional_valid_mask, valid_weight):
    assert value.ndim == 3 and conditional_valid_mask.shape == value.shape[:2]
    assert conditional_valid_mask.dtype == torch.bool and valid_weight >= 1
    assert len(value) % 2 == 0
    assert not conditional_valid_mask[len(value)//2:].any()
    with torch.autocast(value.device.type, enabled=False):
        features = value.detach().reshape(-1, value.shape[-1]).float()
        valid = conditional_valid_mask.reshape(-1).float()
        weights = 1 + (valid_weight - 1) * valid
        moment = features.T @ (features * weights[:, None])
    return moment, weights.sum(), len(features), valid.sum()
