"""Protect repeatedly reused attention; pay its budget in single-use MLPs."""
import time
import torch
import torch.distributed as dist
from common import FIT_IDS

def unit_cost(model,spec):
    cost=0
    for part in spec['layers']:
        layer=model.get_submodule(part['layer']);width=part['pieces']*part['width']
        cost+=width*layer.weight.shape[1-part['axis']]
        if part['axis']==0 and layer.bias is not None:cost+=width
    return cost

@torch.no_grad()
def apply(teacher,student,gates,pack,text,masks,protect_all=False,core_channel_restore_fraction=0.,calibration_score='activation_energy'):
    from native_windows import NativeWindows
    started=time.monotonic();cache=NativeWindows();rank=dist.get_rank();world=dist.get_world_size()
    assert world==8
    core=set(range(student.pre,student.pre+student.core))
    protected=set(range(len(student.blocks))) if protect_all else core
    channel_units=[s for s in pack['descriptors'] if s['kind']=='channel' and s['block'] not in core]
    assert 0<=core_channel_restore_fraction<=1
    observed_units=[s for s in pack['descriptors'] if s['kind']=='channel' and
                    (s['block'] not in core or core_channel_restore_fraction>0)]
    moments={s['id']:torch.zeros(s['groups'],device='cuda',dtype=torch.float32) for s in observed_units}
    counts={s['id']:torch.zeros((),device='cuda') for s in observed_units};handles=[]
    for spec in observed_units:
        assert spec['headsize']==1
        def record(module,inputs,key=spec['id']):
            value=inputs[0].detach();n=min(value.shape[1],32)
            positions=torch.linspace(0,value.shape[1]-1,n,device='cuda').long()
            value=value[:,positions].float().reshape(-1,value.shape[-1])
            moments[key].add_(value.square().sum(0));counts[key].add_(len(value))
        handles.append(teacher.get_submodule(spec['projections'][0]).register_forward_pre_hook(record))
    try:
        fit=list(range(rank,256,world))
        for batch,offset in enumerate(range(0,len(fit),4)):
            ids=fit[offset:offset+4];step=[0,25,50,75][batch%4]
            x=torch.stack([cache.parts[cache.loc[FIT_IDS[i]][0]]['states'][step][cache.loc[FIT_IDS[i]][1]] for i in ids]).cuda()
            xx=torch.cat([x,x]);tt=torch.cat([text[ids],text[ids]]);mm=torch.cat([masks[ids],torch.zeros_like(masks[ids])])
            with torch.autocast('cuda',dtype=torch.bfloat16):teacher(xx,tt,mm)
    finally:
        for handle in handles:handle.remove()
    for key in moments:
        dist.all_reduce(moments[key]);dist.all_reduce(counts[key]);assert counts[key]>0,key
        moments[key].div_(counts[key])
    jacobian=None;jacobian_report=None
    if calibration_score=='guided_jacobian':
        from guided_jacobian import collect
        jacobian,jacobian_report=collect(teacher,text,masks,cache,channel_units)
    else:assert calibration_score=='activation_energy'
    restored=0;restored_heads=[]
    for spec in pack['descriptors']:
        if spec['kind']!='head' or spec['block'] not in protected:continue
        gate=gates[spec['id']];removed=torch.where(gate<.5)[0]
        restored+=len(removed)*unit_cost(student,spec)
        restored_heads.append(dict(id=spec['id'],heads=removed.tolist()))
        # Undo old missing-head compensation when restoring the dense core
        # attention. Other compensated projections keep their original weights.
        for part in spec['layers']:
            layer=student.get_submodule(part['layer']);dense=teacher.get_submodule(part['layer'])
            layer.weight.copy_(dense.weight)
            if layer.bias is not None:layer.bias.copy_(dense.bias)
        gate.fill_(1);pack['removed'][spec['id']]=[]
    restored_channels=[]
    if core_channel_restore_fraction:
        for spec in observed_units:
            if spec['block'] not in core:continue
            key=spec['id'];gate=gates[key];removed=torch.where(gate<.5)[0]
            n=int(len(removed)*core_channel_restore_fraction/8)*8
            if not n:continue
            dense_projection=teacher.get_submodule(spec['projections'][0]).weight.float()
            importance=dense_projection.square().sum(0)*moments[key]
            indices=removed[importance[removed].argsort(descending=True)[:n]]
            remaining_fraction=(len(removed)-n)/len(removed)
            for part in spec['layers']:
                layer=student.get_submodule(part['layer']);dense=teacher.get_submodule(part['layer'])
                if part['axis']==1:
                    # Scale the original missing-channel compensation to the
                    # remaining deficit; restored columns retain dense weights.
                    layer.weight.copy_((dense.weight.float()+remaining_fraction*(layer.weight.float()-dense.weight.float())).to(layer.weight))
                else:
                    layer.weight.copy_(dense.weight)
                    if layer.bias is not None:layer.bias.copy_(dense.bias)
            restored+=n*unit_cost(student,spec);gate[indices]=1
            pack['removed'][key]=torch.where(gate<.5)[0].tolist()
            restored_channels.append(dict(id=key,channels=indices.tolist(),remaining_removed=len(removed)-n,
                                          old_projection_compensation_fraction=remaining_fraction))
    assert restored>0
    candidates=[]
    for spec in channel_units:
        key=spec['id'];kept=torch.where(gates[key]>.5)[0]
        weight=student.get_submodule(spec['projections'][0]).weight.float()
        score=jacobian[key] if jacobian is not None else weight.square().sum(0)*moments[key]
        order=kept[score[kept].argsort()];cost=unit_cost(student,spec)*8
        for offset in range(0,len(order)-15,8):
            group=order[offset:offset+8]
            candidates.append((float(score[group].sum())/cost,key,group.tolist(),cost))
    candidates.sort(key=lambda row:(row[0],row[1],row[2]))
    charged=0;changes={}
    for score,key,group,cost in candidates:
        if charged>=restored:break
        gates[key][group]=0;charged+=cost;changes.setdefault(key,[]).extend(group)
    assert charged>=restored and charged-restored<.001*pack['dense_parameters']
    for key in changes:pack['removed'][key]=torch.where(gates[key]<.5)[0].tolist()
    before=pack['compact_parameters'];pack['compact_parameters']=before+restored-charged
    assert pack['compact_parameters']<=before
    report=dict(policy='preserve_all_attention_ablation' if protect_all else 'preserve_repeated_core_attention',
      core_blocks=sorted(core),protected_attention_blocks=sorted(protected),core_visits=4,
      restored_core_heads=restored_heads,restored_parameters=restored,
      core_channel_restore_fraction=core_channel_restore_fraction,restored_core_channels=restored_channels,
      additionally_pruned_single_use_parameters=charged,additional_removed_channels=changes,
      previous_compact_parameters=before,compact_parameters=pack['compact_parameters'],
      fit_calibration_prompts=256,diagnostic_calibration_prompts=0,
      calibration_states=[0,25,50,75],calibration_uses_both_cfg_branches=True,
      score='Squared projection-column norm times dense native-state input second moment',
      additional_calibration_seconds=time.monotonic()-started)
    if jacobian_report:
        report.update(score=jacobian_report['metric'],guided_jacobian_calibration=jacobian_report)
    if rank==0:print('RECURRENT_BUDGET',report,flush=True)
    return report
