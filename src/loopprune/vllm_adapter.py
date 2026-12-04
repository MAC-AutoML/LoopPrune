"""Native SDXSv3 denoiser pipeline for vLLM-Omni v0.11.0rc1."""
import sys
import torch
from torch import nn
from vllm_omni.diffusion.data import DiffusionOutput
from .runtime import ExecutionSession, read_manifest


class SDXSv3Pipeline(nn.Module):
    def __init__(self, od_config, prefix='sdxsv3'):
        super().__init__()
        self.manifest = read_manifest(od_config.model)
        self.vae = None  # Explicit denoiser-only scope, no VAE loaded.

    def load_weights(self):
        self.session = ExecutionSession(self.manifest)
        self.transformer = self.session.model

    @torch.inference_mode()
    def forward(self, request):
        return DiffusionOutput(output=self.session.sample(request))


def get_post_process(od_config):
    return lambda output: output


def register():
    from vllm_omni.diffusion import registry
    # This release's registry takes a fixed package-relative module tuple.
    # Register our real module under that package name; spawned clients call
    # this function too. Model initialization still runs the upstream loader.
    key = 'vllm_omni.diffusion.models.sdxsv3.vllm_adapter'
    sys.modules[key] = sys.modules[__name__]
    registry._DIFFUSION_MODELS['SDXSv3Pipeline'] = ('sdxsv3', 'vllm_adapter', 'SDXSv3Pipeline')
    registry._DIFFUSION_POST_PROCESS_FUNCS['SDXSv3Pipeline'] = 'get_post_process'
