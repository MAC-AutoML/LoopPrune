"""Run the existing DPG scorer with its mPLUG-only ModelScope adapter."""
import os
import json
from pathlib import Path
import sys

ROOT = Path(os.environ["LOOPPRUNE_ASSETS"])
sys.path.insert(0,str(ROOT/'third_party'/'Looped-DiT'))

os.environ['EP_DPG_SAMPLES']='1'
import modelscope.pipelines
from mplug_adapter import MPlugVQA

def mplug_pipeline(task,model,device='gpu',**kwargs):
    return MPlugVQA(model,device)

# Spawned scorer workers execute this module too, before importing the pipeline.
modelscope.pipelines.pipeline=mplug_pipeline

if __name__=='__main__':
    from looped_dit.eval.dpg import main
    main()
