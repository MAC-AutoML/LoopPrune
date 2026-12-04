"""Paths for one self-contained fixed-method training run."""
import os
from pathlib import Path

PAPER = Path(os.environ["LOOPPRUNE_WORK"]).resolve()
OUT = PAPER
ROOT = Path(os.environ["LOOPPRUNE_ASSETS"]).resolve()
VERSION = "loopprune-fixed"
FIT_IDS = [*range(48), *range(64, 272)]
DIAGNOSTIC_IDS = list(range(48, 64))


def install():
    import jr_common
    return jr_common
