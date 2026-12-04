"""Per-model 256-fit/16-diagnostic data, without changing frozen pilot caches."""
import json
import hashlib
from pathlib import Path
from common import install,FIT_IDS,DIAGNOSTIC_IDS

common=install()
INDICES=FIT_IDS+DIAGNOSTIC_IDS


def folder(model):
    assert model in ['b16','b32','sdxsv3','surjo']
    return common.OUT/'preparation'/model


def require_ready(model):
    if model=='b16':
        path=common.OUT/'data/ready.json'
        assert json.loads(path.read_text())['ready']
        return
    metadata=json.loads((folder(model)/'data_ready.json').read_text())
    assert metadata['ready'] and metadata['model']==model
    assert metadata['fit_prompts']==256 and metadata['diagnostic_prompts']==16
    assert metadata['original_indices']==list(range(272))
    assert metadata['sampler']==common.SAMPLERS[model]
    assert metadata['manifest_sha256']==hashlib.sha256((common.OUT/'data/manifest.json').read_bytes()).hexdigest()


def looped_paths(model):
    assert model in ['b16','b32']
    require_ready(model)
    return common.OUT/'data/encoded.pt',(common.OUT/'data/replay.pt' if model=='b16' else folder(model)/'replay.pt')


def looped_batch_data(model,device='cuda'):
    import torch
    encoded,replay=looped_paths(model)
    data=torch.load(encoded,map_location='cpu',weights_only=True)
    images=torch.load(replay,map_location='cpu',weights_only=True)[INDICES].to(device)
    return images,data['text'][INDICES].to(device),data['mask'][INDICES].to(device)


class NativeData:
    def __init__(self,name):
        import torch
        require_ready(name)
        self.name=name
        self.data={k:v[INDICES].cuda() for k,v in torch.load(folder(name)/'replay.pt',map_location='cpu',weights_only=True).items()}
        assert len(self.data['clean'])==272

    def batch(self,ids,t,noise):
        import torch
        d=self.data;clean=d['clean'][ids].float();shape=(len(ids),)+(1,)*(clean.ndim-1)
        signal=t.reshape(shape);x=(signal*clean+(1-signal)*noise).to(torch.bfloat16)
        if self.name=='sdxsv3':
            timestep=(1-t).to(torch.bfloat16);pos=d['pos'][ids]
            calls=[((x,d['context_'+branch][ids],timestep,pos,d['mask_'+branch][ids]),{}) for branch in ('c','u')]
        else:
            ctx=torch.cat([d['context_u'][ids],d['context_c'][ids]]);mask=torch.cat([d['mask_u'][ids],d['mask_c'][ids]])
            calls=[((torch.cat([x,x]),torch.cat([t,t]),ctx),dict(ctx_mask=mask,deepsup=False,loop_iters=2))]
        return dict(calls=calls)
