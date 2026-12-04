"""Native teacher and sampler construction for training and export."""
from jr_common import ROOT
from loopprune.models import Looped as _Looped, SDXS as _SDXS, Surjo as _Surjo


class Looped(_Looped):
    def __init__(self, model):
        super().__init__(model, ROOT)


class SDXS(_SDXS):
    def __init__(self):
        super().__init__(ROOT)


class Surjo(_Surjo):
    def __init__(self):
        super().__init__(ROOT)
