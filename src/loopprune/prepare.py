"""Regenerate teacher trajectories from the released backbones and COCO captions."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

from .config import MODELS, RESOURCE_ROOT
from .evaluation import write_json

PERCENT_STEPS = (0, 12, 25, 37, 50, 62, 75, 87, 95)
FIT = [*range(48), *range(64, 272)]
DIAGNOSTIC = list(range(48, 64))
ORDER = FIT + DIAGNOSTIC


def atomic_save(value, path):
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    target = path.with_suffix(".tmp")
    torch.save(value, target)
    target.replace(path)


def captions_from_coco(path):
    order = json.loads((RESOURCE_ROOT / "data/coco_selection.json").read_text())
    payload = json.loads(path.read_text())
    captions = {(str(item["image_id"]), hashlib.sha256(item["caption"].strip().encode()).hexdigest()):
                item["caption"].strip() for item in payload["annotations"]}
    return [{"original_index": i, "caption": captions[str(image_id), digest]}
            for i, (image_id, digest) in enumerate(order)]


def fold(parts, key, length):
    import torch

    value = torch.empty((length, *parts[0][key].shape[1:]), dtype=parts[0][key].dtype)
    indices = [i for part in parts for i in part["indices"]]
    if sorted(indices) != list(range(length)):
        raise ValueError("Unexpected rows in the teacher replay cohort.")
    for part in parts:
        value[part["indices"]] = part[key]
    return value


def trajectory(sampler, name, captions, seed, wanted, device):
    import torch

    from trajectory import native_euler_step
    from native_flow import Trajectory

    count = len(captions)
    generator = torch.Generator(device).manual_seed(seed)
    steps = MODELS[name]["steps"]
    states = {}
    if name in {"b16", "b32"}:
        ids, mask = sampler.encoder.tokenize(captions)
        text = sampler.encoder.encode(ids, mask).to(torch.bfloat16)
        x = torch.randn(count, 3, 512, 512, device=device, generator=generator,
                        dtype=text.dtype) * 2
        initial = x.clone()
        for step in range(steps + 1):
            if step in wanted:
                states[step] = (x.float() if name == "b16" else x).cpu()
            if step < steps:
                x = native_euler_step(sampler.model, x, text, mask, step)
        return {"text": text.cpu(), "mask": mask.cpu(), "clean": x.clamp(-1, 1).cpu().bfloat16(),
                "initial_noise": initial.cpu(), "raw_endpoint": x.float().cpu()}, states, None

    if name == "sdxsv3":
        pipe = sampler.pipe
        model = pipe.transformer
        cfg = model.config
        context_c, mask_c = pipe.encode_prompt(captions, str(device))
        context_u, mask_u = pipe.encode_prompt([""] * count, str(device))
        side = 512 // pipe.vae_scale_factor
        raw = torch.randn(count, cfg.channels, side, side, device=device,
                          dtype=torch.bfloat16, generator=generator)
        x = pipe.pack_latents(raw, cfg.patch)
        pos = pipe.prepare_position_ids(count, context_c.shape[1], side // cfg.patch,
                                        side // cfg.patch, str(device))
        mask_c = torch.cat([mask_c, mask_c.new_ones(count, x.shape[1])], 1)
        mask_u = torch.cat([mask_u, mask_u.new_ones(count, x.shape[1])], 1)
        scheduler = pipe.scheduler
        scheduler.set_timesteps(steps, device=device)
        times = [float(t / scheduler.config.num_train_timesteps) for t in scheduler.timesteps]
    else:
        model = sampler.model
        tokens = sampler.tok([""] * count + captions, padding="max_length",
                             truncation=True, max_length=128, return_tensors="pt").to(device)
        context_u, context_c = sampler.enc(**tokens).last_hidden_state.to(torch.bfloat16).chunk(2)
        mask_u, mask_c = tokens["attention_mask"].to(torch.bfloat16).chunk(2)
        x = torch.randn(count, 128, 16, 16, device=device, dtype=torch.bfloat16, generator=generator)
        scheduler = None
        times = [step / steps for step in range(steps)]
    data = dict(clean=x, initial_noise=x.clone(), context_c=context_c, context_u=context_u,
                mask_c=mask_c, mask_u=mask_u)
    if name == "sdxsv3":
        data["pos"] = pos
    engine = Trajectory(name, data, torch.arange(count, device=device), scheduler)
    for step in range(steps):
        if step in wanted:
            states[step] = x.cpu()
        x = engine(model, step, x)
    data["clean"] = x
    return {key: tensor.cpu() for key, tensor in data.items()}, states, times


def write_schema(work, name, sampler, data, rows, times, starts, calibration, parts):
    import torch

    from architecture import descriptors
    from jr_common import SAMPLERS

    model = sampler.pipe.transformer if name == "sdxsv3" else sampler.model
    configs = json.loads((RESOURCE_ROOT / "data/sparse_targets.json").read_text())
    shapes = {key: list(weight.shape) for key, weight in model.named_parameters()}
    specs = descriptors(name, shapes)
    count = sum(weight.numel() for weight in model.parameters())
    model_config = sampler.cfg.to_dict() if name in {"b16", "b32"} else dict(model.config)
    schema = dict(model=name, config=model_config, loop_count=MODELS[name]["loops"],
                  descriptors=specs, dense_parameters=count, weights={})
    for key in configs[name]:
        if key + ".weight" not in shapes:
            raise ValueError(f"The official checkpoint no longer provides projection {key}.")
        schema["weights"][key] = torch.empty(0)
    atomic_save(schema, work / "inputs/schema.pt")
    if name != "b16":
        write_json(work / f"references/{name}_structure.json",
                   {"descriptors": specs, "dense_parameters": count, "config": model_config})

    target = work / "preparation" / name
    replay = data["clean"] if name in {"b16", "b32"} else data
    atomic_save(replay, work / "data/replay.pt" if name == "b16" else target / "replay.pt")
    if name in {"b16", "b32"}:
        atomic_save({"text": data["text"], "mask": data["mask"]}, work / "data/encoded.pt")
        atomic_save(data["raw_endpoint"][ORDER], target / "raw_teacher_endpoint.pt")
    atomic_save({"noise": data["initial_noise"][ORDER], "original_indices": ORDER}, target / "replay_noise.pt")
    manifest = work / "data/manifest.json"
    write_json(manifest, {"rows": rows, "fit_indices": FIT, "diagnostic_indices": DIAGNOSTIC})
    ready = {"ready": True, "model": name, "fit_prompts": 256, "diagnostic_prompts": 16,
             "original_indices": list(range(272)), "sampler": SAMPLERS[name],
             "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
    write_json(work / "data/ready.json" if name == "b16" else target / "data_ready.json", ready)
    cache = work / "preparation" / f"native_windows_{name}"
    meta = {"passed": True, "model": name, "starts": starts, "window": 2,
            "steps": MODELS[name]["steps"], "cfg": MODELS[name]["cfg"], "loops": MODELS[name]["loops"],
            "calibration_steps": calibration, "native_times": times, "original_indices": ORDER,
            "fit_original_indices": FIT, "diagnostic_original_indices": DIAGNOSTIC,
            "teacher_preparation_seconds": 0.0, "parts": parts}
    write_json(cache / "manifest.json", meta)


def main():
    import torch
    import torch.distributed as dist

    from .models import create_sampler

    parser = argparse.ArgumentParser()
    parser.add_argument("--assets", required=True, type=Path)
    parser.add_argument("--work", required=True, type=Path)
    parser.add_argument("--model", required=True, choices=MODELS)
    parser.add_argument("--coco", required=True, type=Path)
    args = parser.parse_args()
    os.environ.update(LOOPPRUNE_WORK=str(args.work), LOOPPRUNE_ASSETS=str(args.assets))
    sys.path.insert(0, str(RESOURCE_ROOT / "recipe"))
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl")
    try:
        rank = dist.get_rank()
        if dist.get_world_size() != 8:
            raise ValueError("The fixed recipe uses eight logical ranks and a global batch of 32.")
        device = torch.device("cuda", torch.cuda.current_device())
        torch.backends.cuda.matmul.allow_tf32 = False
        rows = captions_from_coco(args.coco)
        if len(rows) != 272:
            raise ValueError("Expected 272 COCO annotations in the fixed cohort.")
        sampler = create_sampler(args.model, args.assets, device="cuda")
        steps = MODELS[args.model]["steps"]
        starts = sorted(set(min(steps - 2, s * steps // 100) for s in PERCENT_STEPS))
        calibration = [s * steps // 100 for s in (0, 25, 50, 75)]
        wanted = set(starts + calibration)
        if args.model == "b16":
            wanted.update(s + 2 for s in starts)
        indices = list(range(rank, 64, 8))
        remaining = list(range(64 + rank, 272, 8))
        groups = [(48771 + rank, indices)] + [
            (48771 + rank + offset * 8, remaining[offset:offset + 4])
            for offset in range(0, len(remaining), 4)
        ]
        result, states, ordered = [], {}, []
        with torch.inference_mode():
            for seed, group in groups:
                values, block_states, times = trajectory(
                    sampler, args.model, [rows[i]["caption"] for i in group],
                    seed, wanted, device
                )
                ordered.extend(group)
                result.append(values)
                for index, value in block_states.items():
                    states.setdefault(index, []).append(value)
        cache = args.work / "preparation" / f"native_windows_{args.model}"
        atomic_save({"original_indices": ordered, "states": {i: torch.cat(v) for i, v in states.items()}},
                    cache / f"rank{rank}.pt")
        path = args.work / "data/teacher_shards"
        atomic_save({"indices": ordered, **{k: torch.cat([r[k] for r in result]) for k in result[0]}},
                    path / f"rank{rank}.pt")
        dist.barrier()
        if rank == 0:
            parts = [torch.load(path / f"rank{i}.pt", map_location="cpu", weights_only=True, mmap=True)
                     for i in range(8)]
            data = {key: fold(parts, key, 272) for key in parts[0] if key != "indices"}
            write_schema(args.work, args.model, sampler, data, rows, times, starts, calibration,
                         [{"rank": i, "original_indices": part["indices"]} for i, part in enumerate(parts)])
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
