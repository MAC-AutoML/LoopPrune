"""Joint mask/recovery lookahead through the actual 100-step shared-loop sampler.

This is a longer-compute experiment: 12 retained / 16 computed optimizer
updates, not the 192 / 208 point-distillation control. No new fit prompts.
"""
import torch
import torch.distributed as dist
from common import install, FIT_IDS, DIAGNOSTIC_IDS
common=install()

def patch(source):
    start=source.index('    def update(step):');end=source.index('    def capture():',start)
    source=source[:start]+('    def update(step):\n'
      '        nonlocal computed_steps\n'
      '        values = ENDPOINT_UPDATE(step,opt,ema,parameters,gates,student,teacher,objective,images,text,masks,rank)\n'
      '        computed_steps += 1\n'
      '        return values\n\n'
      '    @torch.no_grad()\n'
      '    def validation():\n'
      '        return ENDPOINT_VALIDATE(student,text,masks,rank)\n\n')+source[end:]
    for old,new in [('        for _ in range(4):\n','        for _ in range(1):\n'),
                    ('v.div_(world*4)','v.div_(world)'),
                    ('            for j in range(4):update','            for j in range(1):update'),
                    ('restore(best_state);accepted_steps+=4','restore(best_state);accepted_steps+=1')]:
        assert source.count(old)==1,old
        source=source.replace(old,new)
    return source

class NativeEndpoint:
    def __init__(self,full_scope,usage,engine):
        from trajectory import native_euler_step,reverse_reconstruction
        self.step=native_euler_step;self.reverse=reverse_reconstruction
        self.full=full_scope;self.usage=usage;self.history=[];self.engine=engine
        root=common.PAPER/'experiment_plans/jr_fit256_rerun_20261107/preparation/b16'
        paired=torch.load(root/'replay_noise.pt',map_location='cpu',weights_only=True)
        raw=torch.load(root/'raw_teacher_endpoint.pt',map_location='cpu',weights_only=True)
        mapping={old:i for i,old in enumerate(paired['original_indices'])}
        ids=[mapping[old] for old in FIT_IDS+DIAGNOSTIC_IDS]
        self.noise=paired['noise'][ids].cuda();self.targets=raw[ids].cuda()
        assert len(self.noise)==272 and torch.isfinite(self.targets).all()
        self.permutation=torch.randperm(256,generator=torch.Generator().manual_seed(190113)).tolist()

    def ids(self,step,rank):
        offset=((step-1)%8)*32+rank*4
        ids=self.permutation[offset:offset+4];self.usage.update(ids)
        return torch.tensor(ids,device='cuda')

    def update(self,step,opt,ema,parameters,gates,student,teacher,objective,images,text,masks,rank):
        import time
        started=time.monotonic();ids=self.ids(step,rank)
        opt.zero_grad(set_to_none=True)
        for gate in gates.values():gate.grad=None
        xx=self.noise[ids];tt=text[ids];mm=masks[ids]
        loss=self.reverse(lambda i,x:self.step(student,x,tt,mm,i),xx,self.targets[ids],100,
                          clamp_endpoint=False,preserve_rng_state=False)
        assert torch.isfinite(loss),'Non-finite native endpoint loss'
        # Retain the original loop-intervention recovery term on the same fit
        # examples; it also contributes to the shared mask sensitivity scores.
        torch.manual_seed(2711+rank+step*8)
        t=torch.sigmoid(torch.randn(len(ids),device='cuda')*.8-.8)[:,None,None,None]
        scale=(1-t).clamp_min(.05)
        x=images[ids].float()*t+torch.randn_like(images[ids].float())*2*(1-t)
        intervention_loss=self.intervention(student,teacher,x,tt,mm,scale,(step-1)%4+1)
        intervention_loss.backward()
        # Reverse-time recomputation already accumulated parameter gradients;
        # synchronize explicitly because there is no DDP forward for this loss.
        active=[p for p in parameters if p.grad is not None]
        flat=torch._utils._flatten_dense_tensors([p.grad for p in active])
        dist.all_reduce(flat);flat.div_(dist.get_world_size())
        for p,gradient in zip(active,torch._utils._unflatten_dense_tensors(flat,[p.grad for p in active])):p.grad.copy_(gradient)
        del flat
        assert all(torch.isfinite(p.grad).all() for p in active)
        self.full.clip()
        for group in opt.param_groups:group['lr']=group['base_lr']*min(1,step/3)
        opt.step()
        with torch.no_grad():
            for e,p in zip(ema,parameters):e.lerp_(p,.2)
        seconds=time.monotonic()-started
        row=dict(step=step,endpoint_loss=float(loss),loop_intervention=float(intervention_loss.detach()),seconds=seconds)
        if rank==0:self.history.append(row);print('NATIVE_ENDPOINT_UPDATE',row,flush=True)
        return float(loss+intervention_loss.detach()),float(loss),float(intervention_loss.detach())

    def intervention(self,student,teacher,x,text,mask,scale,n):
        core,rollout,suffix=self.engine.core,self.engine.rollout,self.engine.suffix
        xx=torch.cat([x,x]);tt=torch.cat([text,text]);mm=torch.cat([mask,torch.zeros_like(mask)])
        with torch.autocast('cuda',dtype=torch.bfloat16):
            with torch.no_grad():
                _,prefix=rollout(student,xx,tt,mm,n)
                target=suffix(teacher,core(teacher,prefix),n)
                dense=teacher(xx,tt,mm);tc,tu=dense.chunk(2)
                delta=(tc.float()-tu.float()).abs().mean(1,keepdim=True)
                lo=delta.flatten(1).amin(1)[:,None,None,None];hi=delta.flatten(1).amax(1)[:,None,None,None]
                spatial=1+2*(delta-lo)/(hi-lo+1e-6)
            predicted=suffix(teacher,core(student,prefix),n)
            pc,pu=predicted.float().chunk(2);tc,tu=target.float().chunk(2)
            ec,eu=(pc-tc)/scale,(pu-tu)/scale;eg=(eu+6*(ec-eu))/6
            return .25*(((ec.square()+eu.square()+eg.square())/3)*spatial).mean()/spatial.mean()

    @torch.no_grad()
    def validate(self,student,text,masks,rank):
        ids=torch.arange(256+rank*2,258+rank*2,device='cuda')
        x=self.noise[ids]
        for i in range(100):x=self.step(student,x,text[ids],masks[ids],i)
        loss=(x.float()-self.targets[ids]).square().mean();assert torch.isfinite(loss)
        dist.all_reduce(loss);return float(loss/dist.get_world_size())

    def report(self):
        return dict(native_endpoint_recovery=True,native_endpoint_steps=100,native_endpoint_cfg=6,
          native_endpoint_loops=4,native_endpoint_display_clipping=False,
          derivative='Exact reverse-time state recomputation with all shared student parameter gradients',
          accepted_update_budget=12,computed_update_budget=16,ema_new_weight=.2,
          recovery_compute_matched_to_point_baselines=False,extra_fit_prompts=0,
          endpoint_update_history=self.history)
