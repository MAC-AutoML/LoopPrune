"""Model and benchmark identifiers used in the paper."""

from pathlib import Path

MODELS = {
    "b16": {"loops": 4, "steps": 100, "cfg": 6.0, "size": 512,
            "folder": "Looped-DiT-B16"},
    "b32": {"loops": 4, "steps": 100, "cfg": 6.0, "size": 512,
            "folder": "Looped-DiT-B32"},
    "sdxsv3": {"loops": 2, "steps": 28, "cfg": 4.5, "size": 512,
               "folder": "sdxsv3"},
    "surjo": {"loops": 2, "steps": 50, "cfg": 3.0, "size": 256,
              "folder": "Surjo-Image-Preview"},
}

BENCHMARKS = {
    "geneval": {"prompts": 553, "samples": 4, "source": "data/geneval_evaluation_metadata.jsonl"},
    "dpg": {"prompts": 1065, "samples": 1, "source": "data/benchmarks/dpg/questions.jsonl"},
    "tiif": {"prompts": 2538, "samples": 1, "source": "data/benchmarks/tiif/data"},
    "prism": {"prompts": 700, "samples": 1, "source": "data/benchmarks/prism/captions/en"},
    "corebench": {"prompts": 1080, "samples": 1, "source": "data/benchmarks/corebench/data"},
    "spatial_geneval": {
        "prompts": 1230, "samples": 1, "source": "data/benchmarks/spatial_geneval/eval/SpatialGenEval_T2I_Prompts.jsonl"
    },
}

RESOURCE_ROOT = Path(__file__).resolve().parent / "resources"
