"""Same four-round JR procedure for sparse supports and native looped models."""
import argparse
import copy
import json
import os
import time

import torch
from torch import nn
from torch.nn.utils import parametrize

from jr_common import ROOT,OUT,PAPER,VERSION,case_by_id,initializer,paper_ready,write
from jr_support import StructuralSupport,SparseSupport
from native_repair import DATA,MasterWeight,attach_masters,init


def tree(value,fn):
    if torch.is_tensor(value):return fn(value)
    if isinstance(value,dict):return {k:tree(v,fn) for k,v in value.items()}
    if isinstance(value,list):return [tree(v,fn) for v in value]
    if isinstance(value,tuple):return tuple(tree(v,fn) for v in value)
    return copy.deepcopy(value)


class LoopedObjective(nn.Module):
    def __init__(self,student,teacher):
        super().__init__()
        from reference_fast_jr import JointObjective
        self.objective=JointObjective(student,teacher,.25)
    def forward(self,batch,n):return self.objective(*batch,n)


def attach_native(model,call):
    used=set();handles=[]
    for name,m in model.named_modules():
        if isinstance(m,nn.Linear):handles.append(m.register_forward_hook(lambda m,a,o,name=name:used.add(name)))
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):expected=model(*call[0],**call[1])
    for h in handles:h.remove()
    modules=[];parameters=[];names=sorted(used)
    for name in names:
        module=model.get_submodule(name);wrapper=MasterWeight(module.weight)
        parametrize.register_parametrization(module,'weight',wrapper);modules.append(module);parameters.append(wrapper.master)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):actual=model(*call[0],**call[1])
    assert torch.equal(expected,actual),'FP32 master changed native BF16 execution'
    return modules,parameters,names


def train(case):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from structural_compact import compact,load_compact,parameter_count
    start=time.monotonic();torch.cuda.set_device(int(os.environ['LOCAL_RANK']));dist.init_process_group('nccl')
    rank,world=dist.get_rank(),dist.get_world_size();assert world==8
    native=case['model'] not in ['b16','b32']
    source=torch.load(initializer(case),map_location='cpu',weights_only=True)
    if native:
        from jr_native import prepare,native_model,NativeData,NativeObjective,rollout,normal
        prepare(case['model'],rank,world);teacher=native_model(case['model']);data=NativeData(case['model'])
        ids=torch.arange(2,device='cuda');t=torch.full((2,),.5,device='cuda');clean=data.data['clean'][ids].float()
        example=data.batch(ids,t,torch.zeros_like(clean));call=example['calls'][0]
    else:
        from looped_dit.pipeline import load_model
        teacher,_=load_model(ROOT/'checkpoints'/f"Looped-DiT-{case['model'].upper()}"/f"looped-dit-{case['model']}.pt",torch.device('cuda'))
        base=torch.load(DATA/'data.pt',map_location='cpu',weights_only=True)
        replay=DATA/'replay.pt' if case['model']=='b16' else OUT/'calibration/b32/replay.pt'
        images=torch.load(replay,map_location='cpu',weights_only=True).cuda();text,masks=base['text'].cuda(),base['mask'].cuda()
        example=(images[:2].float(),text[:2],masks[:2]);call=(example,{})
    if case['kind']=='structured':
        support=StructuralSupport(teacher,source,case['model']);student=support.student
    else:
        student=copy.deepcopy(teacher)
        with torch.no_grad():
            for name,weight in source['weights'].items():student.get_submodule(name).weight.copy_(weight.to('cuda'))
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):initial_expected=student(*call[0],**call[1])
    modules,parameters,names=attach_native(student,call) if native else attach_masters(student,example)
    byname=dict(zip(names,parameters))
    if case['kind']=='sparse':support=SparseSupport(student,teacher,source,case,byname)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):initial_actual=student(*call[0],**call[1])
    assert torch.equal(initial_expected,initial_actual),'Mask lifting changed initializer output'
    if native:
        for n in (1,2):
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
                manual,_=rollout(student,call,case['model'],n)
                ordinary=normal(student,call)
            assert torch.equal(manual,ordinary),(case['model'],n,'native manual rollout mismatch')
        objective=NativeObjective(student,teacher,case['model'])
    else:objective=LoopedObjective(student,teacher)
    # Masks are external tensors, not DDP-managed trainable parameters.
    ddp=DistributedDataParallel(objective,device_ids=[torch.cuda.current_device()],broadcast_buffers=False)
    opt=torch.optim.AdamW(parameters,lr=2e-5,betas=(.9,.95),weight_decay=0)
    ema={name:p.detach().clone() for name,p in byname.items()}
    selected_steps=computed_steps=0;rounds=[]
    snapshot_device='cpu' if sum(p.numel() for p in parameters)>600_000_000 else 'cuda'

    def batch(step,validation=False):
        torch.manual_seed((98771 if validation else 2711)+rank+step*world)
        ids=torch.arange(48+2*rank,50+2*rank,device='cuda') if validation else torch.randint(48,(4,),device='cuda')
        t=torch.sigmoid(torch.randn(len(ids),device='cuda')*.8-.8)
        if native:
            clean=data.data['clean'][ids].float();return data.batch(ids,t,torch.randn_like(clean))
        t=t[:,None,None,None];clean=images[ids].float();x=clean*t+torch.randn_like(clean)*2*(1-t)
        return x,text[ids],masks[ids],(1-t).clamp_min(.05)

    @torch.no_grad()
    def validation():
        values=[]
        for n in range(1,case['loops']+1):
            with torch.autocast('cuda',dtype=torch.bfloat16):values.append(objective(batch(0,True),n)[0])
        value=torch.stack(values).mean();dist.all_reduce(value);return float(value/world)

    def update(step):
        nonlocal computed_steps
        opt.zero_grad(set_to_none=True)
        for g in support.gates.values():g.grad=None
        with torch.autocast('cuda',dtype=torch.bfloat16):value=ddp(batch(step),(step-1)%case['loops']+1)
        assert torch.isfinite(value[0]),(case['id'],step,value)
        value[0].backward();assert not any(p.grad is not None for p in teacher.parameters())
        torch.nn.utils.clip_grad_norm_(parameters,.1)
        for group in opt.param_groups:group['lr']=2e-5*min(1,step/10)
        opt.step()
        with torch.no_grad():
            for name,p in byname.items():ema[name].lerp_(p,.05)
            support.enforce(opt,ema,byname)
        computed_steps+=1
        return [float(v.detach()) for v in value]

    def capture():
        clone=lambda x:x.detach().to(snapshot_device,copy=True)
        optclone=lambda x:x.detach().to(snapshot_device if x.device.type=='cuda' else x.device,copy=True)
        return dict(weights=[clone(p) for p in parameters],optimizer=tree(opt.state_dict(),optclone),
          ema={k:clone(v) for k,v in ema.items()},mask=support.capture())

    def restore(saved):
        with torch.no_grad():
            for p,w in zip(parameters,saved['weights']):p.copy_(w)
            for k,v in saved['ema'].items():ema[k].copy_(v)
            support.restore(saved['mask'])
        # Explicit deep copy prevents same-device moment/step aliasing.
        opt.load_state_dict(copy.deepcopy(saved['optimizer']))

    initial=validation()
    if rank==0:print('INITIAL',case['id'],initial,'snapshot',snapshot_device,flush=True)
    for iteration in range(4):
        sensitivity={k:torch.zeros_like(g) for k,g in support.gates.items()}
        for _ in range(4):
            selected_steps+=1;update(selected_steps)
            for k,g in support.gates.items():
                if g.grad is not None:sensitivity[k].add_(g.grad.detach())
        for s in sensitivity.values():dist.all_reduce(s);s.div_(world*4)
        base_state=capture();proposal,proposed_changes=support.propose(sensitivity)
        candidates=[];best=None;best_loss=float('inf');choice=0
        for candidate in (0,1):
            restore(base_state)
            if candidate:support.restore(proposal)
            for j in range(4):update(selected_steps+j+1)
            value=validation();candidates.append(dict(candidate=candidate,heldout_joint_loss=value))
            if value<best_loss:best_loss=value;best=capture();choice=candidate
        restore(best);selected_steps+=4
        rounds.append(dict(round=iteration,candidates=candidates,selected=choice,proposed_mask_changes=proposed_changes,
          heldout_joint_loss=best_loss,selected_steps=selected_steps,seconds=time.monotonic()-start))
        if rank==0:
            write(OUT/'training'/case['id']/'mask_selection.json',dict(initial_loss=initial,rounds=rounds))
            print('MASK_ROUND',case['id'],iteration,choice,best_loss,time.monotonic()-start,flush=True)
        del base_state,best,sensitivity,proposal
    for _ in range(160):
        selected_steps+=1;values=update(selected_steps)
        if rank==0 and selected_steps%10==0:print('TRAIN',case['id'],selected_steps,values,time.monotonic()-start,flush=True)
    assert (selected_steps,computed_steps)==(192,208)
    with torch.no_grad():
        for name,p in byname.items():p.copy_(ema[name])
    final=validation()
    if rank==0:
        count_train=sum(p.numel() for p in parameters)
        masks_export=support.all_masks() if case['kind']=='sparse' else None
        removed=support.removed() if case['kind']=='structured' else None
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):masked_output=student(*call[0],**call[1])
        for module in modules:parametrize.remove_parametrizations(module,'weight',leave_parametrized=True)
        student.requires_grad_(False)
        parity=0.
        if case['kind']=='structured':
            torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
            student.float();fp_call=tree(call,lambda x:x.float() if x.is_floating_point() else x)
            with torch.no_grad():
                reference=student(*fp_call[0],**fp_call[1]);support.close()
                compact(student,source['descriptors'],removed);physical=student(*fp_call[0],**fp_call[1])
                parity=float((reference-physical).norm()/reference.norm().clamp_min(1e-20))
            assert parity<1e-4,parity
            count=parameter_count(student);assert count==source['compact_parameters']
            student.bfloat16();pack={**source,'removed':removed,'state_dict':{k:v.detach().cpu() for k,v in student.state_dict().items()}}
        else:
            with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):folded=student(*call[0],**call[1])
            assert torch.equal(masked_output,folded),'Sparse mask folding changed output'
            state={k:v.detach().cpu() for k,v in student.state_dict().items()}
            for name,mask in masks_export.items():
                w=state[name+'.weight'];assert torch.count_nonzero(w[~mask])==0
                assert abs(1-float(mask.sum())/mask.numel()-case['rate'])<.001
                if case['pattern']=='2of4':assert (mask.reshape(mask.shape[0],-1,4).sum(-1)==2).all()
            count=parameter_count(student);pack=dict(model=case['model'],case=case,loop_count=case['loops'],state_dict=state,masks=masks_export)
        dest=OUT/'exports'/f"{case['id']}.pt";dest.parent.mkdir(parents=True,exist_ok=True)
        tmp=dest.with_suffix('.tmp');torch.save(pack,tmp);tmp.replace(dest)
        # Reload the exact inference representation, including trained non-target linears.
        if case['kind']=='structured':restored,_,_=load_compact(dest,require_validated=False)
        else:
            restored=copy.deepcopy(teacher);restored.load_state_dict(pack['state_dict'],strict=True)
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):
            assert torch.equal(student(*call[0],**call[1]),restored(*call[0],**call[1]))
        dense_count=source['dense_parameters'] if case['kind']=='structured' else parameter_count(teacher)
        report=dict(case=case,method='LoopPrune',method_version=VERSION,model=case['model'],loop_count=case['loops'],
          full_rerun=True,prior_result_reused=False,optimizer_snapshot_isolation=True,accepted_steps=192,computed_steps=208,
          beta=.25,learning_rate=2e-5,global_batch=32,gpus=world,fit_prompts=48,validation_prompts=16,
          trainable_parameters=count_train,trained_linear_layers=names,initial_joint_validation_loss=initial,
          final_joint_validation_loss=final,compact_parameters=count,dense_parameters=dense_count,
          actual_parameter_pruning_rate=1-count/dense_count,target_parameter_pruning_rate=case['rate'] if case['kind']=='structured' else 0,
          training_free=False,restore_function_seconds=time.monotonic()-start,snapshot_device=snapshot_device,
          native_velocity_loss_scale=1 if native else None,native_activation_checkpointing=native,
          rounds=rounds,export_validation=dict(passed=True,fp32_masked_vs_physical_relative_error=parity,
            bf16_reload_exact=True,initializer_forward_preserved=True,native_manual_forward_exact=native,
            support_constraints_verified=True,all_trained_linear_weights_exported=True))
        write(dest.with_suffix('.json'),report);print('NEW_JR_EXPORT',case['id'],time.monotonic()-start,flush=True)
    dist.barrier();dist.destroy_process_group()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['train','prepare_native']);p.add_argument('--case');p.add_argument('--model',choices=['surjo','sdxsv3'])
    a=p.parse_args();paper_ready();init()
    if a.command=='prepare_native':
        import torch.distributed as dist
        from jr_native import prepare
        torch.cuda.set_device(int(os.environ['LOCAL_RANK']));dist.init_process_group('nccl')
        prepare(a.model,dist.get_rank(),dist.get_world_size());dist.destroy_process_group()
    else:train(case_by_id(a.case))
