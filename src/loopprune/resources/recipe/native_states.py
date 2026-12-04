"""Native-state inputs for the frozen method on the remaining looped models."""
import json
from pathlib import Path
from common import install,FIT_IDS,DIAGNOSTIC_IDS
common=install()
INDICES=FIT_IDS+DIAGNOSTIC_IDS

class NativeStates:
    def __init__(self,name):
        import torch
        self.name=name;self.folder=common.OUT/'preparation'/('native_windows_'+name)
        self.manifest=json.loads((self.folder/'manifest.json').read_text());assert self.manifest['passed']
        assert self.manifest['original_indices']==INDICES
        self.parts=[torch.load(self.folder/f'rank{r}.pt',map_location='cpu',weights_only=True,mmap=True) for r in range(8)]
        self.loc={old:(r,j) for r,row in enumerate(self.parts) for j,old in enumerate(row['original_indices'])}
        self.starts=self.manifest['starts'];self.calibration=self.manifest['calibration_steps'];self.steps=self.manifest['steps']
        self.time_hist=[0]*len(self.starts);self.draws=0
        source=common.OUT/'preparation'/name/'replay.pt'
        if name=='b32':
            encoded=torch.load(common.OUT/'data/encoded.pt',map_location='cpu',weights_only=True)
            self.text=encoded['text'][INDICES].cuda();self.mask=encoded['mask'][INDICES].cuda();self.images=torch.load(source,map_location='cpu',weights_only=True)[INDICES].cuda()
        else:
            self.data={k:v[INDICES].cuda() for k,v in torch.load(source,map_location='cpu',weights_only=True).items()}
        self.current_ids=None
    def at(self,ids,step,grad=False):
        import torch
        old=[INDICES[i] for i in ids.tolist()]
        x=torch.stack([self.parts[self.loc[i][0]]['states'][step][self.loc[i][1]] for i in old]).cuda()
        self.current_ids=ids
        if self.name=='b32':
            return x,self.text[ids],self.mask[ids],x.new_full((len(ids),1,1,1),max(1-step/self.steps,.05))
        native_time=self.manifest['native_times'][step]
        t=torch.full((len(ids),),native_time,device='cuda')
        from native_flow import conditional_call
        if self.name=='sdxsv3':calls=[conditional_call(self.name,self.data,ids,x,t,b) for b in ('c','u')]
        else:
            calls=[((torch.cat([x,x]),torch.cat([t,t]),torch.cat([self.data['context_u'][ids],self.data['context_c'][ids]])),dict(ctx_mask=torch.cat([self.data['mask_u'][ids],self.data['mask_c'][ids]]),deepsup=False,loop_iters=2))]
        return dict(calls=calls)
    def batch(self,ids,validation=False):
        import torch
        slot=3 if validation else int(torch.randint(len(self.starts),(1,),device='cuda'))
        if not validation:self.time_hist[slot]+=len(ids);self.draws+=len(ids)
        return self.at(ids,self.starts[slot])
    def report(self):
        return dict(native_trajectory_training=True,native_window_weight=0.,native_time_sampling_distribution='uniform',native_window_starts=self.starts,
            native_cache_preparation_seconds=self.manifest['teacher_preparation_seconds'],native_cache_extra_training_prompts=0,
            native_fit_sample_draws_local=self.draws,native_student_window_calls_local=0,native_time_bin_fit_samples_local=self.time_hist)

def teacher(name):
    import torch
    if name=='b32':
        from looped_dit.pipeline import load_model
        model,_=load_model(common.ROOT/'checkpoints/Looped-DiT-B32/looped-dit-b32.pt',torch.device('cuda'))
    else:
        from jr_native import native_model
        model=native_model(name)
    return model.eval().requires_grad_(False)
