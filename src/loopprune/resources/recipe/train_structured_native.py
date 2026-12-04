"""The frozen full-student recipe with native time, loop phase and state adapters."""
import argparse,copy,hashlib,json,os,sys,types
from pathlib import Path
import sys
from common import install
common=install()

def main():
    import torch
    import torch.distributed as dist
    from full_scope import FullScope
    from native_states import NativeStates
    from loop_hidden_matching import LoopHiddenMatching,patch
    from training_resume import RecoveryState, patch as patch_resume
    parser=argparse.ArgumentParser();parser.add_argument('--case',required=True);case=common.case_by_id(parser.parse_args().case)
    assert case['model'] in ['b32','sdxsv3','surjo'] and case['kind']=='structured' and case['frozen_method']
    assert common.paper_ready()['active_model']==case['model']
    common.paper_ready()
    path=common.CODE/'jr_train_general.py';source=path.read_text()
    if case['model']=='b32':full=FullScope()
    else:
        from native_full_scope import NativeFullScope
        full=NativeFullScope();full.model_name=case['model']
    native=None;used=set()
    class ParameterMap(dict):
        def __getitem__(self,key):
            return super().__getitem__(key if super().__contains__(key) else key+'.weight')
        def __contains__(self,key):return super().__contains__(key) or super().__contains__(key+'.weight')
    def attach(student,example):
        nonlocal native
        modules,parameters,names=full.attach(student,example[0]) if case['model']=='b32' else full.attach_call(student,example[1]);native=NativeStates(case['model'])
        return modules,parameters,full.names
    def batch(ids,validation):
        if not validation:used.update(ids.cpu().tolist())
        return native.batch(ids,validation)
    def gather():
        rows=[None]*8;dist.all_gather_object(rows,dict(ids=sorted(used),hist=native.time_hist))
        assert len(set().union(*(set(row['ids']) for row in rows)))==256
        return [sum(row['hist'][i] for row in rows) for i in range(len(native.starts))]
    replacements={
        "base=torch.load(DATA/'data.pt',map_location='cpu',weights_only=True)":"base=torch.load(OUT/'data/encoded.pt',map_location='cpu',weights_only=True)",
        "replay=DATA/'replay.pt' if case['model']=='b16' else OUT/'calibration/b32/replay.pt'":"replay=FIXED_REPLAY",
        "images=torch.load(replay,map_location='cpu',weights_only=True).cuda();text,masks=base['text'].cuda(),base['mask'].cuda()":"ids=list(range(48))+list(range(64,272))+list(range(48,64));images=torch.load(replay,map_location='cpu',weights_only=True)[ids].cuda();text,masks=base['text'][ids].cuda(),base['mask'][ids].cuda()",
        'modules,parameters,names=attach_native(student,call) if native else attach_masters(student,example)':'modules,parameters,names=FIXED_ATTACH(student,(example,call))',
        'byname=dict(zip(names,parameters))':'byname=PARAMETER_MAP(zip(names,parameters))',
        "ddp=DistributedDataParallel(objective,device_ids=[torch.cuda.current_device()],broadcast_buffers=False)":"ddp=DistributedDataParallel(objective,device_ids=[torch.cuda.current_device()],broadcast_buffers=False,find_unused_parameters=True)",
        'opt=torch.optim.AdamW(parameters,lr=2e-5,betas=(.9,.95),weight_decay=0)':'opt=FULL_SCOPE.optimizer()',
        'ema={name:p.detach().clone() for name,p in byname.items()}':'ema=PARAMETER_MAP({name:p.detach().clone() for name,p in byname.items()})',
        "torch.arange(48+2*rank,50+2*rank,device='cuda') if validation else torch.randint(48,(4,),device='cuda')":"torch.arange(256+2*rank,258+2*rank,device='cuda') if validation else torch.randint(256,(4,),device='cuda')",
        'return x,text[ids],masks[ids],(1-t).clamp_min(.05)':'return FIXED_BATCH(ids,validation)',
        'torch.nn.utils.clip_grad_norm_(parameters,.1)':'FULL_SCOPE.gradients(step);FULL_SCOPE.clip()',
        "for group in opt.param_groups:group['lr']=2e-5*min(1,step/10)":"for group in opt.param_groups:group['lr']=group['base_lr']*min(1,step/10)",
        'for module in modules:parametrize.remove_parametrizations(module,\'weight\',leave_parametrized=True)':'FULL_SCOPE.detach()',
        "rounds=rounds,export_validation=dict(":"rounds=rounds,export_validation=dict(",
        'fit_prompts=48,validation_prompts=16':'fit_prompts=256,validation_prompts=16,unique_fit_prompts_used=256',
        'assert (selected_steps,computed_steps)==(192,208)':'assert (selected_steps,computed_steps)==(192,208)\n    global_hist=GATHER_USAGE()',
        "write(dest.with_suffix('.json'),report);print('NEW_JR_EXPORT'":"report.update(FULL_SCOPE.report());report.update(NATIVE_REPORT());report.update(native_time_bin_fit_samples_global=global_hist,direct_original_initializer=True,continuation=False,fixed_update_budget=True,maximum_restore_seconds=1800,loop_hidden_matching=True,loop_hidden_matching_weight=.25,legacy_initializer_weights_reused=False)\n        write(dest.with_suffix('.json'),report);print('NEW_JR_EXPORT'",
    }
    replacements["clean=data.data['clean'][ids].float();return data.batch(ids,t,torch.randn_like(clean))"]='return FIXED_BATCH(ids,validation)'
    import jr_native
    from model_data import require_ready,NativeData
    jr_native.prepare=lambda name,rank,world:require_ready(name)
    jr_native.NativeData=NativeData
    for before,after in replacements.items():
        assert source.count(before)==1,before
        source=source.replace(before,after)
    source=patch_resume(source)
    recovery=RecoveryState(common.OUT/'training'/case['id']/'resume.pt',case,lambda:native,used,full)
    import jr_support
    old_shared=jr_support.is_shared_mlp
    jr_support.is_shared_mlp=lambda name,model: (jr_support.is_shared(name,model) and name.split('.')[-2] in ['img_mlp','txt_mlp']) if model in ['b16','b32'] else old_shared(name,model)
    # Explicit masks preserve selected numerical zeros in the reconstructed export.
    support_source=Path(jr_support.__file__).read_text()
    before="active=source['weights'][name].ne(0).cuda()"
    assert support_source.count(before)==1
    support_source=support_source.replace(before,"active=(source['masks'][name] if 'masks' in source else source['weights'][name].ne(0)).cuda()")
    support=types.ModuleType('fixed_sparse_support');support.__file__=jr_support.__file__;exec(compile(support_source,support.__file__,'exec'),support.__dict__)
    support.is_shared_mlp=jr_support.is_shared_mlp
    refpath=common.CODE/'reference_fast_jr.py';refsource=patch(refpath.read_text());hidden=LoopHiddenMatching(.25)
    ref=types.ModuleType('fixed_sparse_loop_objective');ref.__file__=str(refpath);ref.LOOP_HIDDEN_DISTANCE=hidden.loss;exec(compile(refsource,str(refpath),'exec'),ref.__dict__)
    engine=types.ModuleType('fixed_general_engine');engine.__file__=str(path)
    engine.FIXED_REPLAY=common.OUT/'preparation/b32/replay.pt'
    engine.FIXED_ATTACH=attach;engine.FULL_SCOPE=full;engine.PARAMETER_MAP=ParameterMap;engine.FIXED_BATCH=batch;engine.GATHER_USAGE=gather;engine.NATIVE_REPORT=lambda:native.report()
    engine.RECOVERY_STATE=recovery
    exec(compile(source,str(path),'exec'),engine.__dict__)
    engine.SparseSupport=support.SparseSupport
    class Objective(engine.nn.Module):
        def __init__(self,student,teacher):super().__init__();self.objective=ref.JointObjective(student,teacher,.25)
        def forward(self,batch,n):return self.objective(*batch,n)
    engine.LoopedObjective=Objective
    native_path=common.CODE/'jr_native.py';native_source=native_path.read_text()
    changes={
        "with torch.no_grad():inter_target.append(suffix(self.teacher,core(self.teacher,state,self.name,n),self.name,n))":
            "with torch.no_grad():teacher_core=core(self.teacher,state,self.name,n);inter_target.append(suffix(self.teacher,teacher_core,self.name,n))",
        "inter.append(suffix(self.teacher,core(self.student,state,self.name,n),self.name,n))":
            "student_core=core(self.student,state,self.name,n);inter.append(suffix(self.teacher,student_core,self.name,n))\n            hidden_values.append((student_core['x'].float()-teacher_core['x'].detach().float()).square().mean()/teacher_core['x'].detach().float().square().mean().clamp_min(1e-6))",
        "calls=batch['calls'];target=[];pred=[];inter=[];inter_target=[]":
            "calls=batch['calls'];target=[];pred=[];inter=[];inter_target=[];hidden_values=[]",
        "return full+self.beta*intervention,full.detach(),intervention.detach()":
            "return full+self.beta*intervention+.25*sum(hidden_values)/len(hidden_values),full.detach(),intervention.detach()",
    }
    for before,after in changes.items():
        assert native_source.count(before)==1,before
        native_source=native_source.replace(before,after)
    native_module=types.ModuleType('fixed_native_objective');native_module.__file__=str(native_path)
    exec(compile(native_source,str(native_path),'exec'),native_module.__dict__)
    jr_native.NativeObjective=native_module.NativeObjective
    engine.init();engine.train(case)
    if int(os.environ['RANK'])==0:
        dest=common.OUT/'exports'/(case['id']+'.json');report=json.loads(dest.read_text());prepared=json.loads(common.initializer(case).with_suffix('.json').read_text())
        assert prepared['passed'] and prepared['case']==case and prepared['optimizer_updates']==0
        report.update(cycle_resolved_initializer=prepared,training_wrapper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),reference_algorithm_sha256=hashlib.sha256(refpath.read_bytes()).hexdigest(),executed_engine_sha256=hashlib.sha256(source.encode()).hexdigest(),frozen_sparse_objective_sha256=hashlib.sha256(refsource.encode()).hexdigest())
        if case['model']=='b32':report.update(hidden.report())
        report.update(native_objective_source_sha256=hashlib.sha256(native_source.encode()).hexdigest(),native_phase_state_preserved=True,resumed_at_accepted_step=recovery.resumed_at);common.write(dest,report)
if __name__=='__main__':main()
