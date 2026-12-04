"""Native model adapters using the evaluation samplers and original loop counts."""

from pathlib import Path
import sys

from PIL import Image
import torch

from .exports import load_compact, load_sparse


def enable_looped_dit(assets):
    path = assets / "third_party" / "Looped-DiT"
    if path.is_dir() and str(path) not in sys.path:
        sys.path.insert(0, str(path))


def export_path(pack):
    return pack["_path"]

class Looped:
    def __init__(self, name, assets, device="cuda", export=None):
        from looped_dit.pipeline import TextEncoder, load_model
        if export is not None and export.get("descriptors") is not None:
            self.model, self.cfg, _ = load_compact(export_path(export), assets, device=device)
        else:
            checkpoint = assets / "checkpoints" / f"Looped-DiT-{name.upper()}" / f"looped-dit-{name}.pt"
            self.model, self.cfg = load_model(checkpoint, torch.device(device))
            if export is not None:
                load_sparse(self.model, export)
        self.encoder = TextEncoder(str(assets / 'checkpoints' / 'flan-t5-large'), self.cfg.prompt_length, torch.device(device))

    def __call__(self, prompts, seed):
        from looped_dit.pipeline import generate
        torch.manual_seed(seed)
        return generate(self.model, self.encoder, prompts, self.cfg.image_size, 100, 6., 4, self.cfg.noise_scale)


class SDXS:
    def __init__(self, assets, device="cuda", export=None):
        self.device = device
        path = assets / 'checkpoints' / 'sdxsv3'
        sys.path.insert(0, str(path))
        from pipeline_sdxsv3 import build_pipeline
        self.pipe = build_pipeline(str(path), device=device, dtype=torch.bfloat16)
        if export is not None and "descriptors" in export:
            self.pipe.transformer, _, _ = load_compact(export_path(export), assets, device=device)
        elif export is not None:
            load_sparse(self.pipe.transformer, export)

    def __call__(self, prompts, seed):
        torch.manual_seed(seed)
        return self.pipe(prompt=prompts, width=512, height=512, num_inference_steps=28,
                         guidance_scale=4.5, generator=torch.Generator(self.device).manual_seed(seed)).images


class Surjo:
    def __init__(self, assets, device="cuda", export=None):
        from diffusers import AutoencoderKLFlux2
        from transformers import AutoTokenizer, AutoModelForMaskedLM
        self.device = device
        ckpt = assets / 'checkpoints'
        sys.path.insert(0, str(ckpt / 'Surjo-Image-Preview'))
        from modeling_surjo_image_preview import SurjoImagePreviewDiT
        if export is not None and "descriptors" in export:
            self.model, _, _ = load_compact(export_path(export), assets, device=device)
        else:
            self.model = SurjoImagePreviewDiT.from_pretrained(
                ckpt / "Surjo-Image-Preview", torch_dtype=torch.bfloat16
            ).to(device).eval()
            if export is not None:
                load_sparse(self.model, export)
        path = str(ckpt / 'LFM2.5-Encoder-230M')
        self.tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        self.enc = AutoModelForMaskedLM.from_pretrained(path, trust_remote_code=True, dtype=torch.bfloat16).to(device).eval().lfm2
        self.vae = AutoencoderKLFlux2.from_pretrained(str(ckpt / 'FLUX.2-small-decoder-vae'), subfolder='vae', torch_dtype=torch.bfloat16).to(device).eval()

    @torch.no_grad()
    def __call__(self, prompts, seed):
        n = len(prompts)
        ids = self.tok([''] * n + prompts, padding='max_length', truncation=True, max_length=128, return_tensors='pt').to(self.device)
        ctx = self.enc(**ids).last_hidden_state.to(torch.bfloat16)
        mask = ids['attention_mask'].to(torch.bfloat16)
        z = torch.randn(n, 128, 16, 16, device=self.device, dtype=torch.bfloat16,
                        generator=torch.Generator(self.device).manual_seed(seed))
        for i in range(50):
            t = torch.full((2*n,), i / 50, device=self.device)
            with torch.autocast(torch.device(self.device).type, dtype=torch.bfloat16):
                out = self.model(torch.cat([z,z]), t, ctx, ctx_mask=mask, deepsup=False, loop_iters=2)
            vu, vc = out.float().chunk(2)
            z = (z + (vu + 3. * (vc-vu))/50).to(torch.bfloat16)
        mean = self.vae.bn.running_mean.float().view(1,-1,1,1)
        std = (self.vae.bn.running_var.float() + float(self.vae.config.batch_norm_eps)).sqrt().view(1,-1,1,1)
        lat = (z.float()*std + mean).to(torch.bfloat16)
        lat = lat.view(n,32,2,2,16,16).permute(0,1,4,2,5,3).reshape(n,32,32,32)
        imgs = (self.vae.decode(lat).sample.clamp(-1,1)+1)/2
        return [Image.fromarray((im.permute(1,2,0).float().cpu().numpy()*255).astype('uint8')) for im in imgs]



def create_sampler(name, assets, checkpoint=None, device="cuda"):
    assets = Path(assets).resolve()
    enable_looped_dit(assets)
    export = None
    if checkpoint is not None:
        export = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if export.get("model", name) != name:
            raise ValueError(f"The checkpoint belongs to {export['model']}, not {name}.")
        export["_path"] = Path(checkpoint).resolve()
    if name in {"b16", "b32"}:
        return Looped(name, assets, device, export)
    if name == "sdxsv3":
        return SDXS(assets, device, export)
    if name == "surjo":
        return Surjo(assets, device, export)
    raise ValueError(f"Unknown model {name}.")
