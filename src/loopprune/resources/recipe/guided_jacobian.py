"""Gate-Jacobian energy under the same guided distance used for recovery."""
import time
import torch
import torch.distributed as dist
from torch import nn
from common import FIT_IDS

def probe_loss(prediction,scale,spatial,generator=None,signs=None):
    value=prediction.float() if prediction.dtype in [torch.float16,torch.bfloat16] else prediction
    conditional,unconditional=value.chunk(2)
    if signs is None:
        signs=[torch.empty_like(conditional).bernoulli_(.5,generator=generator).mul_(2).sub_(1) for _ in range(3)]
    guided=(unconditional+6*(conditional-unconditional))/6
    weight=(spatial/spatial.mean()).sqrt()
    return ((conditional*signs[0]+unconditional*signs[1]+guided*signs[2])*weight/scale).sum()/(3*conditional.numel())**.5

def collect(teacher,text,masks,cache,units,probes=2):
    started=time.monotonic();rank=dist.get_rank();world=dist.get_world_size();assert world==8
    gates={s['id']:nn.Parameter(torch.ones(s['groups'],device='cuda')) for s in units}
    scores={key:torch.zeros_like(gate) for key,gate in gates.items()};handles=[];total_probes=0
    fit=list(range(rank,256,world));identity_exact=False
    try:
        for batch,offset in enumerate(range(0,len(fit),4)):
            ids=fit[offset:offset+4];step=[0,25,50,75][batch%4]
            x=torch.stack([cache.parts[cache.loc[FIT_IDS[i]][0]]['states'][step][cache.loc[FIT_IDS[i]][1]] for i in ids]).cuda()
            xx=torch.cat([x,x]);tt=torch.cat([text[ids],text[ids]]);mm=torch.cat([masks[ids],torch.zeros_like(masks[ids])])
            if batch==0:
                with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):reference=teacher(xx,tt,mm)
                for unit in units:
                    gate=gates[unit['id']]
                    def gate_input(module,args,gate=gate):return (args[0]*gate.to(args[0].dtype),)
                    handles.append(teacher.get_submodule(unit['projections'][0]).register_forward_pre_hook(gate_input))
            with torch.enable_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                prediction=teacher(xx,tt,mm)
                conditional,unconditional=prediction.float().chunk(2)
                delta=(conditional-unconditional).abs().mean(1,keepdim=True)
                lo=delta.flatten(1).amin(1)[:,None,None,None];hi=delta.flatten(1).amax(1)[:,None,None,None]
                spatial=(1+2*(delta-lo)/(hi-lo+1e-6)).detach()
                scale=prediction.new_full((len(ids),1,1,1),max(1-step/100,.05))
                if batch==0:
                    assert torch.equal(reference,prediction.detach()),'Unit calibration gates changed the frozen dense forward'
                    identity_exact=True;del reference
                for probe in range(probes):
                    generator=torch.Generator('cuda').manual_seed(615083+rank+batch*world+probe*world*1000)
                    loss=probe_loss(prediction,scale,spatial,generator=generator)
                    gradients=torch.autograd.grad(loss,list(gates.values()),retain_graph=probe<probes-1)
                    for key,gradient in zip(gates,gradients):
                        assert torch.isfinite(gradient).all(),key
                        scores[key].add_(gradient.detach().float().square())
                    total_probes+=1
            del prediction,conditional,unconditional,loss,gradients
    finally:
        for handle in handles:handle.remove()
    assert all(p.grad is None for p in teacher.parameters()),'Dense weights must remain frozen'
    for value in scores.values():dist.all_reduce(value);value.div_(world*total_probes)
    report=dict(metric='Hutchinson diagonal gate-Jacobian energy of the recovery conditional/unconditional/CFG distance',
      teacher_loops=4,cfg=6,fit_prompts=256,probes_per_minibatch=probes,global_pruning_gradient_probes=world*total_probes,
      teacher_weights_frozen=True,gradient_targets='Standalone single-use MLP projection-input gates only',
      dense_identity_forward_exact=identity_exact,seconds=time.monotonic()-started)
    if rank==0:print('GUIDED_JACOBIAN_CALIBRATION',report,flush=True)
    return scores,report
