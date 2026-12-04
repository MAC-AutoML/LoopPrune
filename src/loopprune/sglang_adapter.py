"""SDXSv3 registered pipeline and denoising stage for SGLang Diffusion."""
from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import ComposedPipelineBase
from sglang.multimodal_gen.runtime.pipelines_core.executors.sync_executor import SyncExecutor
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from .runtime import ExecutionSession, read_manifest


class SDXSv3DenoisingStage(PipelineStage):
    def __init__(self, session):
        super().__init__()
        self.session = session

    def forward(self, batch, server_args):
        batch.latents = self.session.sample(batch)
        return batch


class SDXSv3Pipeline(ComposedPipelineBase):
    pipeline_name = 'SDXSv3Pipeline'
    _required_config_modules = []

    def load_modules(self, server_args, loaded_modules=None):
        self.session = ExecutionSession(read_manifest(self.model_path))
        return dict(transformer=self.session.model)

    def build_executor(self, server_args):
        return SyncExecutor(server_args)

    def create_pipeline_stages(self, server_args):
        self.add_stage('denoising', SDXSv3DenoisingStage(self.session))


def register(model_path):
    from sglang.multimodal_gen import registry
    registry._PIPELINE_REGISTRY['SDXSv3Pipeline'] = SDXSv3Pipeline
    registry.register_configs(SamplingParams, PipelineConfig, hf_model_paths=[str(model_path)])
