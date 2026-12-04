"""Native-state distillation and differentiable two-step looped-student windows."""
import json
import torch
from torch.utils.checkpoint import checkpoint
from common import install, FIT_IDS, DIAGNOSTIC_IDS
common=install()

class NativeWindows:
    def __init__(self,window_weight=0.,time_distribution='uniform'):
        cache=common.OUT/'preparation/native_windows_b16'
        self.manifest=json.loads((cache/'manifest.json').read_text());assert self.manifest['passed']
        assert self.manifest['fit_original_indices']==FIT_IDS
        assert self.manifest['diagnostic_original_indices']==DIAGNOSTIC_IDS
        self.starts=self.manifest['starts'];self.width=self.manifest['window'];assert self.width==2
        self.parts=[torch.load(cache/f'rank{r}.pt',map_location='cpu',weights_only=True,mmap=True) for r in range(8)]
        self.loc={old:(r,j) for r,part in enumerate(self.parts) for j,old in enumerate(part['original_indices'])}
        self.ids=FIT_IDS+DIAGNOSTIC_IDS;self.weight=window_weight;self.current=None
        self.draws=0;self.training_draws=0;self.window_calls=0
        assert time_distribution in ['uniform','mixture']
        self.time_distribution=time_distribution;self.time_hist=[0]*len(self.starts)

    def batch(self,ids,text,mask,validation):
        # One shared time per minibatch permits the exact native step schedule;
        # all ranks independently cover the nine windows over the run.
        if validation:slot=3
        elif self.time_distribution=='mixture' and float(torch.rand((),device='cuda'))<.5:
            time=torch.sigmoid(torch.randn((),device='cuda')*.8-.8)
            slot=int((torch.tensor(self.starts,device='cuda')/100-time).abs().argmin())
        else:slot=int(torch.randint(len(self.starts),(1,),device='cuda'))
        start=self.starts[slot];end=start+self.width
        old=[self.ids[i] for i in ids.tolist()]
        if not validation:assert not set(old)&set(DIAGNOSTIC_IDS)
        def get(step):
            return torch.stack([self.parts[self.loc[i][0]]['states'][step][self.loc[i][1]] for i in old]).cuda()
        x=get(start);target=get(end)
        scale=torch.full((len(ids),1,1,1),max(1-start/100,.05),device='cuda')
        self.current=(x,target,start);self.draws+=len(old)
        if not validation:self.training_draws+=len(old);self.time_hist[slot]+=len(old)
        return x,text[ids],mask[ids],scale

    def loss(self,model,prediction,text,mask):
        if not self.weight:return prediction.new_zeros(())
        x,target,start=self.current
        # Match native_euler_step, including BF16 CFG arithmetic and the
        # float32 linspace intervals used to produce the cached targets.
        times=torch.linspace(0.,1.,101,device=x.device)
        pc,pu=prediction.chunk(2);guided=pu+(pc-pu)*6.
        # Native initial noise is BF16; subsequent Euler states are FP32.
        initial=x.to(guided.dtype) if start==0 else x
        denominator=(1-times[start]).clamp_min(.05).expand(len(x),1,1,1)
        state=initial+(guided-initial)/denominator*(times[start+1]-times[start])
        xx=torch.cat([state,state]);tt=torch.cat([text,text]);mm=torch.cat([mask,torch.zeros_like(mask)])
        # Non-reentrant recomputation keeps the native second forward trainable
        # while limiting activation memory for the four shared-core visits.
        second=checkpoint(model,xx,tt,mm,use_reentrant=False,preserve_rng_state=False)
        pc,pu=second.chunk(2);guided=pu+(pc-pu)*6.
        state=state+(guided-state)/(1-times[start+1]).clamp_min(.05)*(times[start+2]-times[start+1])
        # Normalize by window length and CFG as in the existing guided KD term.
        error=(state-target)/((times[start+self.width]-times[start])*6)
        self.window_calls+=1
        return self.weight*error.square().mean()

    def report(self):
        return dict(native_trajectory_training=True,native_window_length=self.width,
          native_window_weight=self.weight,native_window_starts=self.starts,
          native_cache_preparation_seconds=self.manifest['teacher_preparation_seconds'],
          native_cache_extra_training_prompts=0,native_state_sample_draws_local=self.draws,
          native_fit_sample_draws_local=self.training_draws,native_student_window_calls_local=self.window_calls,
          native_time_sampling_distribution=self.time_distribution,native_time_bin_fit_samples_local=self.time_hist,
          extra_student_forwards_per_window_objective=1 if self.weight else 0)
