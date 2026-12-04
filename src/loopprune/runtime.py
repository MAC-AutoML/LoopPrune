"""SDXSv3 denoising runner shared by the PyTorch and diffusion-worker adapters."""

import json
import socket
import statistics
from pathlib import Path
from types import SimpleNamespace

import torch


def read_manifest(path):
    root = Path(path)
    return json.loads((root / "loopprune_runtime.json").read_text())


class ExecutionSession:
    def __init__(self, manifest):
        from .models import create_sampler

        self.manifest = manifest
        resolution = manifest["resolution"]
        batch = manifest["batch"]
        sampler = create_sampler("sdxsv3", manifest["assets"], manifest["checkpoint"])
        pipe = sampler.pipe
        self.model = pipe.transformer
        self.scheduler = pipe.scheduler
        self.setting = {"batch": batch, "resolution": resolution}
        self.steps = 28
        with torch.inference_mode():
            context_c, mask_c = pipe.encode_prompt([manifest["prompt"]] * batch, "cuda")
            context_u, mask_u = pipe.encode_prompt([""] * batch, "cuda")
            self.context = (context_c, context_u)
            config = self.model.config
            side = resolution // pipe.vae_scale_factor
            if side % config.patch:
                raise ValueError("This resolution is incompatible with the native latent patch size.")
            generator = torch.Generator("cuda").manual_seed(manifest["seed"])
            latent = torch.randn(batch, config.channels, side, side, device="cuda",
                                 dtype=torch.bfloat16, generator=generator)
            self.noise = pipe.pack_latents(latent, config.patch)
            self.positions = pipe.prepare_position_ids(
                batch, context_c.shape[1], side // config.patch, side // config.patch, "cuda"
            )
            self.masks = tuple(torch.cat([mask, mask.new_ones(batch, self.noise.shape[1])], 1)
                               for mask in (mask_c, mask_u))
        del sampler, pipe
        if manifest["kernel"] == "cusparselt":
            from .operators import install_semistructured
            self.sparse_layers = install_semistructured(self.model, manifest["checkpoint"])
        elif manifest["kernel"] == "csr":
            from .operators import install_csr
            self.sparse_layers = install_csr(self.model, manifest["checkpoint"])
        else:
            self.sparse_layers = 0

    @torch.inference_mode()
    def sample(self, request):
        if getattr(request, "num_inference_steps", self.steps) != self.steps:
            raise ValueError("The native SDXSv3 serving path uses 28 Euler steps.")
        self.scheduler.set_timesteps(self.steps, device="cuda")
        x = self.noise.clone()
        cc, cu = self.context
        mc, mu = self.masks
        for t in self.scheduler.timesteps:
            scaled = (t / self.scheduler.config.num_train_timesteps).expand(x.shape[0]).bfloat16()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                c = self.model(x, cc, scaled, self.positions, mc)
                u = self.model(x, cu, scaled, self.positions, mu)
            x = self.scheduler.step(u + 4.5 * (c - u), t, x, return_dict=False)[0]
        return x


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def register_manifest(args):
    folder = args.output / "pipeline"
    folder.mkdir(parents=True, exist_ok=True)
    checkpoint = args.assets / "checkpoints/sdxsv3"
    for component in ("transformer", "vae", "scheduler"):
        path = checkpoint / component
        link = folder / component
        if not path.is_dir():
            raise FileNotFoundError(path)
        if not link.is_symlink() and not link.exists():
            link.symlink_to(path.resolve(), target_is_directory=True)
        if link.resolve() != path.resolve():
            raise ValueError(f"Pipeline directory already refers to a different {component}.")
    (folder / "loopprune_runtime.json").write_text(json.dumps({
        "checkpoint": str(args.checkpoint.resolve()), "assets": str(args.assets.resolve()),
        "prompt": args.prompt, "batch": args.batch, "resolution": args.resolution,
        "seed": args.seed, "kernel": args.kernel,
    }, indent=2))
    (folder / "model_index.json").write_text(json.dumps({"_class_name": "SDXSv3Pipeline", "_diffusers_version": "0.35.1"}))
    return folder


def runner(backend, folder):
    if backend == "pytorch":
        session = ExecutionSession(read_manifest(folder))
        req = SimpleNamespace(num_inference_steps=28)
        return session, lambda: session.sample(req)

    if backend == "vllm":
        from . import vllm_adapter
        from vllm_omni.diffusion.data import OmniDiffusionConfig
        from vllm_omni.diffusion.request import OmniDiffusionRequest
        from vllm_omni.diffusion.worker.gpu_worker import GPUWorker

        vllm_adapter.register()
        config = OmniDiffusionConfig(model=str(folder), model_class_name="SDXSv3Pipeline",
                                     master_port=free_port(), num_gpus=1, tp_size=1, sp_degree=1,
                                     dit_cpu_offload=False, text_encoder_cpu_offload=False,
                                     vae_cpu_offload=False)
        worker = GPUWorker(local_rank=0, rank=0, od_config=config)
        session = worker.pipeline.session
        request = OmniDiffusionRequest(num_inference_steps=28, guidance_scale=4.5,
                                       height=session.setting["resolution"], width=session.setting["resolution"],
                                       num_outputs_per_prompt=session.setting["batch"], save_output=False)

        def invoke():
            result = worker.execute_model([request], config)
            if result.error:
                raise RuntimeError(result.error)
            return result.output

        return session, invoke

    from . import sglang_adapter
    from sglang.multimodal_gen.configs.sample.sampling_params import DataType
    from sglang.multimodal_gen.runtime.managers.gpu_worker import GPUWorker
    from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
    from sglang.multimodal_gen.runtime.server_args import ServerArgs, set_global_server_args

    sglang_adapter.register(folder)
    port = free_port()
    config = ServerArgs(model_path=str(folder), num_gpus=1, tp_size=1, sp_degree=1,
                        ulysses_degree=1, ring_degree=1, master_port=port,
                        dit_cpu_offload=False, text_encoder_cpu_offload=False, vae_cpu_offload=False)
    set_global_server_args(config)
    worker = GPUWorker(local_rank=0, rank=0, master_port=port, server_args=config)
    session = worker.pipeline.session
    request = Req(data_type=DataType.IMAGE,
                  num_inference_steps=28, guidance_scale=4.5, height=session.setting["resolution"],
                  width=session.setting["resolution"], num_outputs_per_prompt=session.setting["batch"],
                  save_output=False)

    def invoke():
        result = worker.execute_forward([request])
        if getattr(result, "error", None):
            raise RuntimeError(result.error)
        return result.latents

    return session, invoke


def benchmark(args):
    import time

    if not torch.cuda.is_available():
        raise RuntimeError("The SDXSv3 worker benchmark requires a CUDA device.")
    folder = register_manifest(args)
    session, invoke = runner(args.backend, folder)
    for _ in range(args.warmup):
        invoke()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    measurements = []
    for _ in range(args.repeats):
        before = time.perf_counter()
        result = invoke()
        torch.cuda.synchronize()
        measurements.append(time.perf_counter() - before)
    if not torch.is_tensor(result) or not torch.isfinite(result).all():
        raise RuntimeError("The native diffusion worker did not return finite denoising latents.")
    properties = {"backend": args.backend, "kernel": args.kernel, "sparse_layers": session.sparse_layers,
                  "latency_seconds": statistics.median(measurements), "rounds": measurements,
                  "peak_gpu_bytes": torch.cuda.max_memory_allocated(), "output_shape": list(result.shape)}
    torch.save(result.cpu(), args.output / "latents.pt")
    (args.output / "result.json").write_text(json.dumps(properties, indent=2) + "\n")
    print(json.dumps(properties, indent=2))
