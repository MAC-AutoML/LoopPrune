"""Native latent-model calls and unchanged full denoising trajectories."""
import torch


def conditional_call(name,data,ids,x,native_time,branch='c'):
    x=x.to(torch.bfloat16)
    if name=='sdxsv3':
        return ((x,data['context_'+branch][ids],native_time.to(torch.bfloat16),data['pos'][ids],data['mask_'+branch][ids]),{})
    assert name=='surjo'
    return ((x,native_time,data['context_'+branch][ids]),
            dict(ctx_mask=data['mask_'+branch][ids],deepsup=False,loop_iters=2))


def predict(model,call,name,checkpointed=False):
    if checkpointed:
        from jr_native import rollout
        return rollout(model,call,name,1)[0]
    return model(*call[0],**call[1])


def native_time_and_target(name,signal,clean,noise):
    # SDXS follows decreasing noise sigma; Surjo follows increasing signal time.
    assert name in ['sdxsv3','surjo']
    return ((1-signal,noise-clean) if name=='sdxsv3' else (signal,clean-noise))


class Trajectory:
    def __init__(self,name,data,ids,scheduler=None,checkpointed=False):
        assert name in ['sdxsv3','surjo']
        self.name=name;self.data=data;self.ids=ids;self.scheduler=scheduler;self.checkpointed=checkpointed
        self.steps=28 if name=='sdxsv3' else 50
        if name=='sdxsv3':
            assert scheduler is not None and not scheduler.config.stochastic_sampling
            scheduler.set_timesteps(28,device=data['clean'].device)

    def __call__(self,model,index,x):
        d=self.data;ids=self.ids;size=len(ids)
        with torch.autocast('cuda',dtype=torch.bfloat16):
            if self.name=='sdxsv3':
                t=self.scheduler.timesteps[index]
                tt=(t/self.scheduler.config.num_train_timesteps).expand(size).to(torch.bfloat16)
                c=predict(model,conditional_call(self.name,d,ids,x,tt,'c'),self.name,self.checkpointed)
                u=predict(model,conditional_call(self.name,d,ids,x,tt,'u'),self.name,self.checkpointed)
                guided=u+4.5*(c-u)
            else:
                t=torch.full((2*size,),index/50,device=x.device)
                call=((torch.cat([x,x]),t,torch.cat([d['context_u'][ids],d['context_c'][ids]])),
                      dict(ctx_mask=torch.cat([d['mask_u'][ids],d['mask_c'][ids]]),deepsup=False,loop_iters=2))
                u,c=predict(model,call,self.name,self.checkpointed).float().chunk(2)
        if self.name=='sdxsv3':
            # Reset the native scheduler index for reverse-time recomputation.
            self.scheduler._step_index=index
            return self.scheduler.step(guided,t,x,return_dict=False)[0]
        return (x+(u+3*(c-u))/50).to(torch.bfloat16)
