"""Set up and run one fixed LoopPrune experiment."""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .config import MODELS, RESOURCE_ROOT
from .evaluation import write_json

RECIPE = RESOURCE_ROOT / "recipe"
METHOD = "loopprune-fixed"


def configure(args):
    rate = 0.5 if args.format == "2of4" else args.rate
    if rate is None or not 0 < rate < 1:
        raise ValueError("Use a pruning fraction between zero and one, or choose --format 2of4.")
    structured = args.format == "structured"
    light = args.model == "b16" and structured and abs(rate - .1) < 1e-8
    key = f"{args.model}-{args.format}-{rate:g}"
    flags = {
        "id": key, "model": args.model, "rate": rate,
        "loops": MODELS[args.model]["loops"],
        "kind": "structured" if structured else "sparse",
        "method": "ours", "variant": "original", "fit_prompts": 256,
        "validation_prompts": 16, "min_gpus": 8, "frozen_method": True,
        "implementation_status": "ready",
        "optimizer_scope": "full", "optimizer_recipe": "native_full_precision_master",
        "native_trajectory": True, "native_window_weight": .25 if light else 0.,
        "loop_hidden_matching_weight": 0. if light else .25,
        "final_steps": 318 if light else 160,
        "initializer": "loopprune", "initializer_relative": f"initializers/{key}.pt",
        "schema_initializer_relative": "inputs/schema.pt",
        "cycle_dispersion_weight": 1.0, "minimum_retained_fraction": .50,
        "conditional_valid_text_covariance_weight": 16.0,
    }
    if not structured:
        flags["pattern"] = "2of4" if args.format == "2of4" else f"u{round(rate*100)}"
        flags["initializer_kind"] = "cycle_weightwise_dense"
    else:
        flags["initializer_kind"] = "cycle_resolved_global_dense"
        if args.model == "b16":
            exact = {"0.1": .938, "0.2": .868, "0.3": .754}
            flags["maximum_retained_flops_fraction"] = exact.get(f"{rate:g}", 1 - rate)
            flags["dense_flops_reference_relative"] = "references/b16_dense_flops.json"
            source = RESOURCE_ROOT / "data/b16_dense_flops.json"
            write_json(args.work / flags["dense_flops_reference_relative"],
                       json.loads(source.read_text()))

    target = args.work / "cases.json"
    if target.exists() and json.loads(target.read_text()) != [flags]:
        raise ValueError("Choose a fresh work directory for a different model or pruning setting.")
    write_json(target, [flags])
    write_json(args.work / "protocol.json", {
        "active_model": args.model, "method_version": METHOD, "fit_prompts": 256,
        "diagnostic_prompts": 16, "research_frozen": True,
        "source_algorithm_sha256": hashlib.sha256((RECIPE / "reference_fast_jr.py").read_bytes()).hexdigest()
    })
    return flags


def read_case(work):
    rows = json.loads((work / "cases.json").read_text())
    if len(rows) != 1 or rows[0]["method"] != "ours":
        raise ValueError("Expected one fixed LoopPrune case in the work directory.")
    return rows[0]


def stage_entry(case, stage):
    b16 = case["model"] == "b16"
    structural = case["kind"] == "structured"
    if stage == "prune":
        if structural:
            return "build_cycle_initializer.py" if b16 else "initialize_structured.py"
        return "build_sparse_cycle_initializer.py" if b16 else "build_other_sparse_initializer.py"
    if structural:
        return "train_structured.py" if b16 else "train_structured_native.py"
    return "train_general.py" if b16 else "train_native_ours.py"


def execute(args, stage):
    case = read_case(args.work)
    env = os.environ.copy()
    env.update(
        LOOPPRUNE_ASSETS=str(args.assets.resolve()), LOOPPRUNE_WORK=str(args.work.resolve()),
        OMP_NUM_THREADS=env.get("OMP_NUM_THREADS", "4"),
    )
    prefix = [sys.executable, "-m", "torch.distributed.run"]
    if not args.distributed_args:
        prefix.extend(["--standalone", "--nproc-per-node=8"])
    else:
        prefix.extend(args.distributed_args)

    if stage == "prepare":
        command = prefix + ["--module", "loopprune.prepare", "--assets", str(args.assets),
                            "--work", str(args.work), "--model", case["model"],
                            "--coco", str(args.coco)]
    else:
        cache = args.work / "preparation" / f"native_windows_{case['model']}" / "manifest.json"
        if not cache.is_file():
            raise FileNotFoundError("Prepare the native teacher trajectories before pruning.")
        initializer = args.work / case["initializer_relative"]
        if stage == "recover" and not initializer.is_file():
            raise FileNotFoundError("Run pruning and training-free reconstruction before recovery.")
        command = prefix + [str(RECIPE / stage_entry(case, stage)), "--case", case["id"]]
    start = time.monotonic()
    subprocess.run(command, env=env, check=True)
    if stage == "prune":
        result = json.loads(initializer.with_suffix(".json").read_text())
        if not result.get("passed") or not initializer.is_file():
            raise RuntimeError("The pruning stage did not finish a valid initializer.")
        digest = result.get("initializer_sha256")
        if digest is None:
            with initializer.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
        write_json(args.work / "receipts" / f"{case['id']}_initializer_runtime.json", {
            "initializer_sha256": digest, "wall_seconds": time.monotonic() - start,
        })
    if stage == "recover" and not (args.work / "exports" / f"{case['id']}.pt").is_file():
        raise RuntimeError("The recovery stage exited without an exported checkpoint.")
