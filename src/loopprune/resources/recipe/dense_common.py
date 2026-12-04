"""Official benchmark input locations."""
from loopprune.config import BENCHMARKS
from jr_common import ROOT

SAMPLES = {name: cfg["samples"] for name, cfg in BENCHMARKS.items()}


def sources():
    result = {name: ROOT / cfg["source"] for name, cfg in BENCHMARKS.items()}
    files = list((ROOT / "data/benchmarks/dpg").rglob("*.parquet"))
    if len(files) == 1:
        result["dpg"] = files[0]
    return result
