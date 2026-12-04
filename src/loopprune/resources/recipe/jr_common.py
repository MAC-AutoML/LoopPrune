"""Shared state for the fixed method recipe."""
import json
import os
from pathlib import Path
import sys
import time

from common import PAPER, OUT, ROOT, VERSION
from loopprune.config import MODELS, BENCHMARKS

CODE = Path(__file__).resolve().parent
SAMPLERS = {name: dict(settings, resolution=settings["size"], requested_resolution=settings["size"])
            for name, settings in MODELS.items()}
sys.path.insert(0, str(ROOT / "third_party/Looped-DiT"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def cases():
    rows = json.loads((OUT / "cases.json").read_text())
    if len(rows) != 1 or rows[0]["method"] != "ours":
        raise ValueError("Expected one LoopPrune case per work directory.")
    return rows


def case_by_id(key):
    row, = cases()
    if row["id"] != key:
        raise KeyError(key)
    return row


def initializer(case):
    return PAPER / case["initializer_relative"]


def paper_ready():
    return json.loads((OUT / "protocol.json").read_text())


def status(stage, **details):
    write(OUT / "status.json", dict(stage=stage, updated_at=time.time(), **details))
