"""Command-line interface for pruning, recovery, evaluation and deployment."""

import argparse
import importlib.util
import json
import os
from pathlib import Path

from .config import BENCHMARKS, MODELS


def add_assets(parser):
    parser.add_argument("--assets", type=Path, default=Path(os.environ.get("LOOPPRUNE_ASSETS", "assets")),
                        help="Directory of released checkpoints, benchmarks and upstream source trees")


def add_work(parser):
    parser.add_argument("--work", type=Path, required=True, help="One work directory per model and pruning setting")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="loopprune", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("configure", help="Create a fixed-method experiment")
    add_work(init)
    init.add_argument("--model", choices=MODELS, required=True)
    init.add_argument("--format", choices=("structured", "unstructured", "2of4"), required=True)
    init.add_argument("--rate", type=float, help="Parameter fraction for structured or weight fraction for unstructured")

    for operation, description in {
        "prepare": "Prepare native teacher trajectories on the fixed COCO cohort",
        "prune": "Estimate recurrent importance, allocate a mask and reconstruct weights",
        "recover": "Run gradient recovery and the four matched mask-selection rounds",
    }.items():
        entry = commands.add_parser(operation, help=description)
        add_assets(entry)
        add_work(entry)
        if operation == "prepare":
            entry.add_argument("--coco", type=Path, required=True, help="Public COCO captions_val2014.json")
        entry.add_argument("--distributed-args", nargs=argparse.REMAINDER,
                           help="Optional torchrun arguments, given last. Default is an eight-GPU local run.")

    generate = commands.add_parser("generate", help="Generate images for one of the six benchmark suites")
    judge = commands.add_parser("score", help="Score a completed benchmark cohort")
    for entry in (generate, judge):
        add_assets(entry)
        entry.add_argument("--output", type=Path, required=True)
        entry.add_argument("--benchmark", choices=BENCHMARKS, required=True)
        entry.add_argument("--data", type=Path, help="Override the official prompt/question data location")
    generate.add_argument("--model", choices=MODELS, required=True)
    generate.add_argument("--checkpoint", type=Path, required=True)
    generate.add_argument("--seed", type=int, default=0)
    generate.add_argument("--rank", type=int, default=0)
    generate.add_argument("--world-size", type=int, default=1)
    generate.add_argument("--device", default="cuda")
    generate.add_argument("--limit", type=int, default=0, help="Use only for smoke tests")
    judge.add_argument("--python", help="Python from the judge or detector environment")
    judge.add_argument("--judge", help="Judge checkpoint or served model name")
    judge.add_argument("--judge-tp", type=int, choices=(1, 2, 4, 8), default=1)
    judge.add_argument("--judge-workers", type=int, default=64)
    judge.add_argument("--judge-endpoint", help="TIIF-Bench OpenAI-compatible judge URL")

    summary = commands.add_parser("summarize", help="Report six scores for one shared checkpoint")
    summary.add_argument("--output", type=Path, required=True)

    serve = commands.add_parser("deploy", help="Run a native SDXSv3 diffusion worker")
    add_assets(serve)
    serve.add_argument("--checkpoint", type=Path, required=True)
    serve.add_argument("--output", type=Path, required=True)
    serve.add_argument("--backend", choices=("pytorch", "vllm", "sglang"), required=True)
    serve.add_argument("--kernel", choices=("torch", "cusparselt", "csr"), default="torch")
    serve.add_argument("--prompt", default="A ceramic vase with green leaves on a wooden table.")
    serve.add_argument("--batch", type=int, default=16)
    serve.add_argument("--resolution", type=int, default=768)
    serve.add_argument("--seed", type=int, default=0)
    serve.add_argument("--warmup", type=int, default=2)
    serve.add_argument("--repeats", type=int, default=7)

    doctor = commands.add_parser("doctor", help="List supported models, benchmarks and available libraries")
    add_assets(doctor)
    args = parser.parse_args(argv)
    if hasattr(args, "assets"):
        args.assets = args.assets.resolve()
    if hasattr(args, "work"):
        args.work = args.work.resolve()
    if args.command == "doctor":
        info = {x: importlib.util.find_spec(x) is not None
                for x in ("torch", "transformers", "diffusers", "vllm_omni", "sglang", "pyarrow")}
        print(json.dumps({"models": list(MODELS), "benchmarks": list(BENCHMARKS),
                          "assets": str(args.assets), "libraries": info}, indent=2))
    elif args.command == "configure":
        from .recipe import configure
        print(configure(args)["id"])
    elif args.command in {"prepare", "prune", "recover"}:
        from .recipe import execute
        execute(args, args.command)
    elif args.command in {"generate", "score", "summarize"}:
        from . import evaluation
        if args.command == "summarize":
            print(json.dumps(evaluation.summarize(args.output), indent=2))
        else:
            getattr(evaluation, args.command)(args)
    elif args.command == "deploy":
        from .runtime import benchmark
        if args.batch < 1 or args.resolution < 32 or args.repeats < 1 or args.warmup < 0:
            parser.error("Use positive batch, resolution and repetition counts.")
        benchmark(args)


if __name__ == "__main__":
    main()
