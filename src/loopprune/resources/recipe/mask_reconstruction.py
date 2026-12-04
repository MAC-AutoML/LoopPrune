"""Preserve shared-loop outputs when relocating the channel budget."""
import time
import torch
import torch.distributed as dist

@torch.no_grad()
def compensate(student,gates,pack,swaps,old_gates,images,text,masks,opt,ema,parameters,iteration):
    started=time.monotonic();items=[];index_by_id={id(p):i for i,p in enumerate(parameters)}
    new_gates={key:gate.detach().clone() for key,gate in gates.items()}
    for spec in pack['descriptors']:
        row=swaps.get(spec['id'])
        if not row:continue
        width=spec['headsize']
        expand=lambda ids:[i*width+j for i in ids for j in range(width)]
        drops=expand(row['drop']);adds=expand(row['add'])
        survivors=torch.where((old_gates[spec['id']]>.5)&(new_gates[spec['id']]>.5))[0].tolist()
        for name in spec['projections']:
            module=student.get_submodule(name);master=module.parametrizations.weight[0].master
            value=module.weight.detach().float()
            if drops or adds:
                retained=torch.tensor(expand(survivors),device=value.device)
                importance=value[:,retained].square().sum(0)
                kept=retained[importance.topk(min(128,len(retained))).indices]
                drop=torch.tensor(drops+adds,device=value.device)
                signs=torch.tensor([1.]*len(drops)+[-1.]*len(adds),device=value.device)
                k,d=len(kept),len(drop)
                items.append(dict(name=name,module=module,master=master,kept=kept,drop=drop,
                    drop_weights=value[:,drop].clone()*signs,signs=signs,dropped_count=len(drops),added_count=len(adds),kk=torch.zeros(k,k,device='cuda'),
                    kd=torch.zeros(k,d,device='cuda'),dd=torch.zeros(d,d,device='cuda'),
                    count=torch.zeros((),device='cuda')))
            if master in opt.state:opt.state[master].clear()
    for key,value in old_gates.items():gates[key].copy_(value)
    handles=[]
    try:
        for item in items:
            def hook(module,args,item=item):
                activation=args[0]
                if activation.ndim>2:
                    token_ids=torch.linspace(0,activation.shape[1]-1,min(32,activation.shape[1]),device='cuda').long()
                    activation=activation[:,token_ids]
                activation=activation.reshape(-1,activation.shape[-1]).float()
                x,d=activation[:,item['kept']],activation[:,item['drop']]
                with torch.autocast('cuda',enabled=False):
                    item['kk'].add_(x.T@x);item['kd'].add_(x.T@d);item['dd'].add_(d.T@d);item['count'].add_(len(x))
            # Observe unmasked activations, including newly activated features.
            handles.append(item['module'].register_forward_pre_hook(hook,prepend=True))
        rank,world=dist.get_rank(),dist.get_world_size()
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            for batch,offset in enumerate(range(0,256,4*world)):
                ids=list(range(offset+4*rank,offset+4*rank+4))
                torch.manual_seed(75113+rank+iteration*world+offset*world)
                t=[.1,.35,.65,.9][(batch+iteration)%4]
                x=images[ids].float()*t+2*torch.randn_like(images[ids].float())*(1-t)
                xx,tt=torch.cat([x,x]),torch.cat([text[ids],text[ids]])
                mm=torch.cat([masks[ids],torch.zeros_like(masks[ids])])
                with torch.autocast('cuda',dtype=torch.bfloat16):student(xx,tt,mm)
    finally:
        for handle in handles:handle.remove()
        for key,value in new_gates.items():gates[key].copy_(value)
    records=[]
    for item in items:
        for key in ['kk','kd','dd','count']:dist.all_reduce(item[key])
        kk=item['kk'];ridge=.01*kk.diagonal().mean().clamp_min(1e-6)
        regularized=(kk+kk.T)/2+ridge*torch.eye(len(kk),device='cuda')
        transform=torch.linalg.solve(regularized,item['kd'])
        delta=item['drop_weights']@transform.T
        item['master'][:,item['kept']]+=delta
        previous_ema=ema[index_by_id[id(item['master'])]]
        previous_ema[:,item['kept']]+=(previous_ema[:,item['drop']]*item['signs'])@transform.T
        target_energy=((item['drop_weights']@item['dd'])*item['drop_weights']).sum()
        cross=((delta@item['kd'])*item['drop_weights']).sum()
        fitted=((delta@kk)*delta).sum()
        error=(target_energy-2*cross+fitted).clamp_min(0)/target_energy.clamp_min(1e-20)
        records.append(dict(layer=item['name'],dropped_features=item['dropped_count'],added_features=item['added_count'],
          compensating_features=len(item['kept']),fit_rows=int(item['count']),relative_reconstruction_error=float(error)))
    report=dict(iteration=iteration,fit_prompts=256,diagnostic_prompts_used=0,
      shared_loop_activations_pooled=True,retained_feature_limit=128,ridge_relative=.01,
      newly_added_output_columns_zeroed=False,shared_outputs_reconstructed_for_both_added_and_removed_features=True,
      affected_projection_optimizer_moments_reset=True,
      seconds=time.monotonic()-started,layers=records)
    if dist.get_rank()==0:print('MASK_RECONSTRUCTION',report,flush=True)
    return report
