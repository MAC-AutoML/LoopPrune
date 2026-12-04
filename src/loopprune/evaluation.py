"""Generate and judge the six paper benchmark suites."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid

from .config import BENCHMARKS, RESOURCE_ROOT

JUDGES = {
    "tiif": "Qwen3.8-27B",
    "prism": "Qwen2.5-VL-72B-Instruct",
    "corebench": "Qwen3-VL-32B-Thinking",
    "spatial_geneval": "Qwen2.5-VL-72B-Instruct",
}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def example_source(benchmark, assets, override=None):
    if override:
        return Path(override).resolve()
    if benchmark == "dpg":
        parquet = list((assets / "data/benchmarks/dpg").rglob("*.parquet"))
        if len(parquet) == 1:
            return parquet[0]
    return assets / BENCHMARKS[benchmark]["source"]


def generate(args):
    from .models import create_sampler, enable_looped_dit

    enable_looped_dit(args.assets)
    from looped_dit.eval.benchmarks import load_prompts
    from looped_dit.eval.generate import grid_2x2, output_paths
    from PIL import Image

    data = example_source(args.benchmark, args.assets, args.data)
    prompts = load_prompts(args.benchmark, str(data))
    if args.limit:
        prompts = prompts[:args.limit]
    if not prompts or args.rank < 0 or not args.rank < args.world_size:
        raise ValueError("Expected a nonempty prompt set and 0 <= rank < world size.")
    images = args.output / f"{args.benchmark}_images"
    images.mkdir(parents=True, exist_ok=True)
    count = BENCHMARKS[args.benchmark]["samples"]
    fingerprint = hashlib.sha256()
    with args.checkpoint.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            fingerprint.update(block)
    metadata = {
        "checkpoint_sha256": fingerprint.hexdigest(),
        "model": args.model, "benchmark": args.benchmark, "seed": args.seed,
        "world_size": args.world_size, "prompts": len(prompts), "limit": args.limit,
        "prompt_sha256": hashlib.sha256(json.dumps(
            [[p.index, p.text, p.metadata] for p in prompts], sort_keys=True
        ).encode()).hexdigest()
    }
    stamp = args.output / f"{args.benchmark}_generation.json"
    if stamp.exists() and json.loads(stamp.read_text()) != metadata:
        raise ValueError("The output already belongs to a different generation cohort.")
    write_json(stamp, metadata)

    sampler = None
    for row in prompts[args.rank::args.world_size]:
        paths = output_paths(args.benchmark, images, row, count)
        if args.benchmark == "geneval":
            paths[0].parent.parent.mkdir(parents=True, exist_ok=True)
            (paths[0].parent.parent / "metadata.jsonl").write_text(json.dumps(row.metadata) + "\n")
        if all(path.is_file() for path in paths):
            try:
                for path in paths:
                    with Image.open(path) as image:
                        image.verify()
                continue
            except OSError:
                pass
        if sampler is None:
            sampler = create_sampler(args.model, args.assets, args.checkpoint, args.device)
        seed = args.seed + row.index * 1000 + args.rank * 1_000_000
        import torch

        with torch.inference_mode():
            outputs = sampler([row.text] * count, seed)
        if args.benchmark == "dpg":
            outputs = [grid_2x2(outputs)]
        for image, path in zip(outputs, paths, strict=True):
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
            image.save(temporary, format="PNG")
            temporary.replace(path)
    write_json(args.output / f"{args.benchmark}.rank{args.rank}.json", metadata)


def benchmark_environment(args):
    env = os.environ.copy()
    env["LOOPPRUNE_ASSETS"] = str(args.assets)
    folders = [str(args.assets / "third_party/Looped-DiT")]
    if env.get("PYTHONPATH"):
        folders.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(folders)
    env.setdefault("OMP_NUM_THREADS", "4")
    env.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")
    return env


def score(args):
    images = args.output / f"{args.benchmark}_images"
    if not images.is_dir():
        raise FileNotFoundError(images)
    stamp = json.loads((args.output / f"{args.benchmark}_generation.json").read_text())
    for rank in range(stamp["world_size"]):
        mark = args.output / f"{args.benchmark}.rank{rank}.json"
        if not mark.is_file() or json.loads(mark.read_text()) != stamp:
            raise ValueError(f"Incomplete generation: missing or stale generation receipt for rank {rank}.")
    result = args.output / f"{args.benchmark}_results"
    result.mkdir(parents=True, exist_ok=True)
    bench_files = args.assets / "data/benchmarks"
    weights = args.assets / "checkpoints"
    data = example_source(args.benchmark, args.assets, args.data)
    common = ["--data", data, "--image-dir", images, "--out-dir", result]
    python = args.python or sys.executable
    bench = args.benchmark
    environment = benchmark_environment(args)

    def run(*command):
        subprocess.run([str(x) for x in command], env=environment, check=True)

    if bench == "geneval":
        run(python, RESOURCE_ROOT / "evaluation/geneval_score.py", images,
            "--outfile", result / "results.jsonl",
            "--model-path", weights / "geneval-detector", "--model-config",
            bench_files / "mmdetection/configs/mask2former/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.py")
        run(python, "-m", "looped_dit.eval.geneval.summary_scores",
            result / "results.jsonl", result / "summary.json")
    elif bench == "dpg":
        from PIL import Image

        with Image.open(next(images.glob("*.png"))) as image:
            width, height = image.size
        if width != height or width % 2:
            raise ValueError("DPG-Bench expects an even square 2-by-2 image grid.")
        run(python, RESOURCE_ROOT / "evaluation/dpg_score.py",
            *common, "--resolution", width // 2, "--mplug", weights / "mplug-large")
    elif bench == "tiif":
        if not args.judge_endpoint:
            raise ValueError("Supply the local judge's OpenAI-compatible URL with --judge-endpoint.")
        environment.setdefault("LOOPPRUNE_JUDGE_API_KEY", "local")
        run(python, "-m", "looped_dit.eval.tiif", *common,
            "--eval-script", bench_files / "tiif/eval/eval_with_vlm.py",
            "--judge-model", args.judge or JUDGES[bench],
            "--api-base", args.judge_endpoint, "--api-key-env", "LOOPPRUNE_JUDGE_API_KEY",
            "--max-workers", args.judge_workers)
    else:
        options = []
        if bench == "spatial_geneval":
            module = "spatial_geneval"
            options += ["--rollouts", 1, "--majority", 1]
        else:
            module = "judge"
            options += ["--benchmark", bench]
        if bench == "prism":
            options += ["--prism-script", bench_files / "prism/evaluation/eval_qwen25.py"]
        if bench == "corebench":
            options += ["--samples-per-prompt", 1, "--batch-size", 2048]
        run(python, "-m", f"looped_dit.eval.{module}", *common, *options,
            "--judge-model", args.judge or weights / JUDGES[bench],
            "--tensor-parallel-size", args.judge_tp)

    if not (result / "summary.json").is_file():
        raise RuntimeError("The scorer exited without a summary.json.")
    write_json(result / "provenance.json", {
        "generation": stamp, "benchmark": bench, "judge": args.judge or JUDGES.get(bench)
    })


def summarize(output):
    scores = {}
    run = None
    for benchmark in BENCHMARKS:
        result = output / f"{benchmark}_results"
        provenance = json.loads((result / "provenance.json").read_text())["generation"]
        if provenance.get("limit"):
            raise ValueError("Smoke-test scores cannot enter the formal benchmark mean.")
        if provenance.get("prompts") != BENCHMARKS[benchmark]["prompts"]:
            raise ValueError(f"Expected the full paper split for {benchmark}.")
        identity = tuple(provenance[key] for key in ("checkpoint_sha256", "model", "seed", "world_size"))
        if run is not None and run != identity:
            raise ValueError("All six scores must share one exported checkpoint and seed protocol.")
        run = identity
        item = json.loads((result / "summary.json").read_text())
        scores[benchmark] = 100 * item["overall_score"] if benchmark == "geneval" else item["overall"]
    return {"scores": scores, "average": sum(scores.values()) / len(BENCHMARKS),
            "checkpoint_sha256": run[0], "model": run[1]}
