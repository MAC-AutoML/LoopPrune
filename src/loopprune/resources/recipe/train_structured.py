"""Matched-budget joint pruning/recovery candidates selected on COCO only."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import types
from types import SimpleNamespace
from common import install
common=install()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--case',required=True)
    case=common.case_by_id(parser.parse_args().case)
    assert case['method']=='ours', 'Baseline training is prohibited in this exploration scope'
    import torch
    import torch.distributed as dist
    from native_repair import attach_masters
    from looped_dit.pipeline import load_model
    from diagnostic import evaluate
    source_path=common.CODE/'reference_fast_jr.py'
    assert hashlib.sha256(source_path.read_bytes()).hexdigest()==common.paper_ready()['source_algorithm_sha256']
    source=source_path.read_text()
    full_scope=None
    state_smoothing=None
    hidden_matching=None
    relation_matching=None
    prefix_matching=None
    recovery_schedule=None
    loop_ema_bank=None
    if case.get('optimizer_scope')=='full':
        from full_scope import FullScope
        full_scope=FullScope(case.get('learning_rate',2e-5))
        full_scope.normalize_reuse=case.get('normalize_reused_parameter_lr',False)
        full_scope.single_use_weight_lr_multiplier=case.get('single_use_weight_lr_multiplier',1.)
        if case.get('native_endpoint'):
            full_scope.scales['norm_bias']=.2
        if case.get('loop_phase_recovery'):
            full_scope.groups['phase']=[];full_scope.scales['phase']=50.;full_scope.clip_limits['phase']=.03
    if case.get('recovery_lr_schedule'):
        assert case['recovery_lr_schedule']=='cosine_after_joint_mask_search'
        assert full_scope and not case.get('native_endpoint') and not case.get('recovery_time_budget_seconds')
        from recovery_schedule import CosineRecoverySchedule
        recovery_schedule=CosineRecoverySchedule(case.get('final_steps',160),case.get('cosine_minimum_factor',.1))
    replacements={
      'torch.randint(48, (4,), device="cuda")':'DRAW_IDS()',
      'data_ids = list(range(48+rank*2, 50+rank*2))':'data_ids = list(range(256+rank*2, 258+rank*2))',
      'fit_prompts=48,validation_prompts=16':'fit_prompts=256,validation_prompts=16',
      't = torch.sigmoid(torch.randn(len(ids),device="cuda")*.8-.8)[:,None,None,None]':'t = DRAW_TIME(len(ids), rank, world, validation)',
      'student.requires_grad_(False).float()':'GRID_CHECK(student, teacher, images, text, masks)\n            student.requires_grad_(False).float()',
      'dist.barrier();dist.destroy_process_group()':'GATHER_USAGE();dist.barrier();dist.destroy_process_group()',
    }
    if case.get('loop_state_smoothing_relative_rms'):
        from loop_state_smoothing import LoopStateSmoothing
        state_smoothing=LoopStateSmoothing(case['loop_state_smoothing_relative_rms'])
        before='prediction, prefix = rollout(self.student, xx, tt, mm, n)'
        replacements[before]=before+'\n        prefix = SMOOTH_LOOP_STATE(prefix)'
    if full_scope:
        replacements.update({
          'ddp = DistributedDataParallel(objective, device_ids=[local], broadcast_buffers=False)':
            'ddp = DistributedDataParallel(objective, device_ids=[local], broadcast_buffers=False, find_unused_parameters=True)',
          'opt = torch.optim.AdamW(parameters, lr=args.lr, betas=(.9,.95), weight_decay=0)':'opt = FULL_OPTIMIZER()',
          '        result[0].backward()\n        torch.nn.utils.clip_grad_norm_(parameters, .1)':
            '        result[0].backward()\n        FULL_GRADIENTS(step)\n        FULL_CLIP()',
          'for group in opt.param_groups: group["lr"] = args.lr * min(1,step/10)':
            'for group in opt.param_groups: group["lr"] = group["base_lr"] * min(1,step/10)',
          'for module in modules:parametrize.remove_parametrizations(module,"weight",leave_parametrized=True)':'FULL_DETACH()',
        })
    if case['variant'] in ['local_stratified','exit_match']:
        replacements.update({
          'counterfactual_target = suffix(self.teacher, core(self.teacher, prefix), n)':
            'target_core = core(self.teacher, prefix)\n            counterfactual_target = suffix(self.teacher, target_core, n)',
          'counterfactual = suffix(self.teacher, core(self.student, prefix), n)':
            'student_core = core(self.student, prefix)\n        counterfactual = suffix(self.teacher, student_core, n)\n        state = sum((a.float()-b.float()).square().mean()/b.float().square().mean().clamp_min(1e-6) for a,b in zip(student_core,target_core))/2',
          'return full + self.beta * intervention, full.detach(), intervention.detach()':
            'return full + self.beta * intervention + state, full.detach(), intervention.detach()',
        })
        if case['variant']=='exit_match':
            replacements['return full + self.beta * intervention, full.detach(), intervention.detach()'] = (
              'with torch.no_grad(): target_exit = self.teacher.decode(*target_core)\n'
              '        student_exit = self.student.decode(*student_core)\n'
              '        return full + self.beta * intervention + .25 * distance(student_exit,target_exit), full.detach(), intervention.detach()')
    if case['variant']=='guidance':
        replacements['return (((ec.square()+eu.square()+eg.square())/3)*spatial).mean()/spatial.mean()']=(
            'return (((ec.square()+eu.square()+8*eg.square())/10)*spatial).mean()/spatial.mean()')
    if case['variant']=='replay_flow':
        replacements['return x, text[ids], masks[ids], scale']='SET_CLEAN(images[ids].float())\n        return x, text[ids], masks[ids], scale'
        replacements['return full + self.beta * intervention, full.detach(), intervention.detach()']=(
          'pc,pu = prediction.float().chunk(2)\n'
          '        flow = ((((pc-FLOW_CLEAN)/scale).square())*spatial).mean()/spatial.mean()\n'
          '        return full + self.beta * intervention + .02*flow, full.detach(), intervention.detach()')
    for before,after in replacements.items():
        assert source.count(before)==1,before
        source=source.replace(before,after)
    if recovery_schedule:
        before='for group in opt.param_groups: group["lr"] = group["base_lr"] * min(1,step/10)'
        assert source.count(before)==1
        source=source.replace(before,before+' * RECOVERY_LR_FACTOR(step)')
    native=None
    if case.get('native_trajectory'):
        batch_before=('        t = DRAW_TIME(len(ids), rank, world, validation)\n'
          '        scale = (1-t).clamp_min(.05)\n'
          '        x = images[ids].float()*t + torch.randn_like(images[ids].float())*2*(1-t)\n'
          '        return x, text[ids], masks[ids], scale')
        assert source.count(batch_before)==1
        source=source.replace(batch_before,'        return NATIVE_BATCH(ids,text,masks,validation)')
        before='return full + self.beta * intervention, full.detach(), intervention.detach()'
        assert source.count(before)==1
        source=source.replace(before,'return full + self.beta * intervention + NATIVE_LOSS(self.student,prediction,text,mask), full.detach(), intervention.detach()')
    if case.get('loop_hidden_matching_weight'):
        from loop_hidden_matching import LoopHiddenMatching,patch as hidden_patch
        hidden_matching=LoopHiddenMatching(case['loop_hidden_matching_weight'])
        source=hidden_patch(source)
    if case.get('loop_relation_matching_weight'):
        assert not hidden_matching and not case.get('loop_prefix_matching_weight')
        from loop_relation_matching import LoopRelationMatching,patch as relation_patch
        relation_matching=LoopRelationMatching(case['loop_relation_matching_weight'])
        source=relation_patch(source)
    if case.get('loop_prefix_matching_weight'):
        assert not case.get('native_endpoint') and not case.get('loop_phase_recovery') and not state_smoothing
        from loop_prefix_matching import LoopPrefixMatching,patch as prefix_patch
        prefix_matching=LoopPrefixMatching(case['loop_prefix_matching_weight'])
        source=prefix_patch(source)
    global_exchange=case.get('mask_policy')=='global_channel_exchange' or case.get('mask_refinement')=='single_use_trust_region'
    if global_exchange:
        start=source.index('            if candidate:\n')
        end=source.index('            for j in range(4):update',start)
        proposal='            if candidate:\n                swaps=GLOBAL_PROPOSAL(pack,gates,sensitivity)\n'
        if case.get('mask_compensation')=='activation_ridge':
            proposal+='                RECONSTRUCT_MASK(student,gates,pack,swaps,base[3],images,text,masks,opt,ema,parameters,iteration)\n'
        source=source[:start]+proposal+source[end:]
    if case.get('native_endpoint'):
        from endpoint_recovery import patch
        source=patch(source)
    if case.get('loop_phase_recovery'):
        from loop_phase import patch,install_loader
        source=patch(source);install_loader()
    if case.get('loop_ema_bank'):
        assert full_scope and not case.get('native_endpoint') and not case.get('loop_phase_recovery')
        from loop_ema_bank import LoopEMABank,patch as loop_ema_patch
        loop_ema_bank=LoopEMABank(full_scope.repeat_counts,tuple(case['loop_ema_exposure_powers']))
        source=loop_ema_patch(source)
    engine=types.ModuleType('loopprune_explore');engine.__file__=str(source_path)
    exec(compile(source,str(source_path),'exec'),engine.__dict__)
    engine.OUT=common.OUT/'training'/case['id']
    if loop_ema_bank:
        engine.LOOP_EMA_INITIALIZE=loop_ema_bank.initialize
        engine.LOOP_EMA_UPDATE=loop_ema_bank.update
        engine.LOOP_EMA_SELECT_AND_COPY=loop_ema_bank.select_and_copy
    if recovery_schedule:engine.RECOVERY_LR_FACTOR=recovery_schedule.factor
    if state_smoothing:engine.SMOOTH_LOOP_STATE=state_smoothing.apply
    if hidden_matching:engine.LOOP_HIDDEN_DISTANCE=hidden_matching.loss
    if relation_matching:engine.LOOP_RELATION_DISTANCE=relation_matching.loss
    if prefix_matching:
        engine.CAPTURE_TEACHER_PREFIX=prefix_matching.capture
        engine.LOOP_PREFIX_DISTANCE=prefix_matching.loss
    engine.SOURCES['loopprune']=common.initializer(case);engine.init()
    original_load=torch.optim.AdamW.load_state_dict
    torch.optim.AdamW.load_state_dict=lambda self,state:original_load(self,copy.deepcopy(state))
    usage=set();metrics={};hist=torch.zeros(10,dtype=torch.long);endpoint=None
    def draw_ids():
        ids=torch.randint(256,(4,),device='cuda');usage.update(ids.tolist());return ids
    def draw_time(n,rank,world,validation):
        if validation or case['variant']=='original':
            t=torch.sigmoid(torch.randn(n,device='cuda')*.8-.8)
        elif case['variant'] in ['mixture','replay_flow']:
            original=torch.sigmoid(torch.randn(n,device='cuda')*.8-.8)
            uniform=.02+.96*(rank*n+torch.arange(n,device='cuda')+torch.rand(n,device='cuda'))/(world*n)
            t=torch.where(torch.rand(n,device='cuda')<.5,original,uniform)
        else:
            t=.02+.96*(rank*n+torch.arange(n,device='cuda')+torch.rand(n,device='cuda'))/(world*n)
        if not validation:
            hist.add_(torch.bincount((t.detach().cpu()*10).long().clamp_max(9),minlength=10))
        return t[:,None,None,None]
    def grid_check(student,teacher,images,text,masks):
        metrics['heldout_grid']=evaluate(student,teacher,images,text,masks)
        common.write(engine.OUT/'heldout_grid.json',metrics['heldout_grid'])
        print('RESERVED_COCO_GRID',json.dumps(metrics['heldout_grid']),flush=True)
    def gather_usage():
        rows=[None]*dist.get_world_size()
        dist.all_gather_object(rows,dict(ids=sorted(usage),hist=hist.tolist(),native_hist=native.time_hist if native else None))
        metrics['unique_fit_prompts_used']=len(set().union(*(set(r['ids']) for r in rows)))
        metrics['computed_update_time_histogram']=[sum(r['hist'][i] for r in rows) for i in range(10)]
        if native:metrics['native_time_bin_fit_samples_global']=[sum(r['native_hist'][i] for r in rows) for i in range(len(native.starts))]
        assert metrics['unique_fit_prompts_used']==256
    def load():
        nonlocal native,endpoint
        teacher,_=load_model(common.ROOT/'checkpoints/Looped-DiT-B16/looped-dit-b16.pt',torch.device('cuda'))
        teacher.requires_grad_(False)
        pack=torch.load(common.initializer(case),map_location='cpu',weights_only=True)
        if case.get('initializer_kind')=='cycle_resolved_global_dense':
            prepared=json.loads(common.initializer(case).with_suffix('.json').read_text())
            assert prepared['passed'] and prepared['case']==case and prepared['optimizer_updates']==0
            assert prepared['initialized_from_dense_teacher'] and not prepared['trained_baseline_weights_or_masks_used']
            assert prepared['compact_parameters']==pack['compact_parameters']
            assert hashlib.sha256(common.initializer(case).read_bytes()).hexdigest()==prepared['initializer_sha256']
            accounting=json.loads((common.OUT/'receipts'/f"{case['id']}_initializer_runtime.json").read_text())
            assert accounting['initializer_sha256']==prepared['initializer_sha256']
            metrics['cycle_resolved_initializer']=prepared
            metrics['cold_pruning_preparation_seconds']=accounting['wall_seconds']
            metrics['legacy_initializer_weights_reused']=False
            metrics['initialization_policy']='Fresh dense-teacher pruning; original compact file supplies architecture descriptors only'
        student,gates,handles=engine.lift_and_gate(teacher,pack)
        if case.get('loop_phase_recovery'):
            from loop_phase import pay_budget_and_attach
            metrics['loop_phase_recovery']=pay_budget_and_attach(student,gates,pack)
        data=torch.load(common.OUT/'data/encoded.pt',map_location='cpu',weights_only=True)
        images=torch.load(common.OUT/'data/replay.pt',map_location='cpu',weights_only=True)
        ids=list(range(48))+list(range(64,272))+list(range(48,64))
        images=images[ids].cuda();text=data['text'][ids].cuda();masks=data['mask'][ids].cuda()
        if case.get('mask_policy')=='preserve_repeated_core_attention':
            from recurrent_budget import apply
            metrics['recurrent_budget_initialization']=apply(teacher,student,gates,pack,text,masks,
              case.get('protect_all_attention',False),case.get('core_channel_restore_fraction',0.),case.get('calibration_score','activation_energy'))
        if case.get('loop_phase_recovery'):
            from loop_phase import check_parity
            metrics['loop_phase_recovery'].update(check_parity(student,engine,(images[:2].float(),text[:2],masks[:2])))
        if case.get('native_trajectory'):
            from native_windows import NativeWindows
            native=NativeWindows(case.get('native_window_weight',0.),case.get('native_time_distribution','uniform'))
        attach=full_scope.attach if full_scope else attach_masters
        modules,parameters,names=attach(student,(images[:2].float(),text[:2],masks[:2]))
        if full_scope:
            extra=metrics.get('loop_phase_recovery',{}).get('added_parameters',0)
            assert sum(p.numel() for p in parameters)==pack['dense_parameters']+extra
        if case.get('native_endpoint'):
            from endpoint_recovery import NativeEndpoint
            teacher.eval();student.eval();endpoint=NativeEndpoint(full_scope,usage,engine)
        if prefix_matching:prefix_matching.attach_teacher(teacher)
        return teacher,student,gates,handles,pack,images,text,masks,modules,parameters,names
    engine.load=load;engine.DRAW_IDS=draw_ids;engine.DRAW_TIME=draw_time
    engine.GRID_CHECK=grid_check;engine.GATHER_USAGE=gather_usage
    engine.SET_CLEAN=lambda value:setattr(engine,'FLOW_CLEAN',value)
    if case.get('native_trajectory'):
        engine.NATIVE_BATCH=lambda *args:native.batch(*args)
        engine.NATIVE_LOSS=lambda *args:native.loss(*args)
    if case.get('native_endpoint'):
        engine.ENDPOINT_UPDATE=lambda *args:endpoint.update(*args)
        engine.ENDPOINT_VALIDATE=lambda *args:endpoint.validate(*args)
    if global_exchange:
        from global_exchange import propose
        if case.get('mask_refinement')=='single_use_trust_region':
            def local_exchange(pack,gates,sensitivity):
                core=set(metrics['recurrent_budget_initialization']['core_blocks'])
                allowed={s['block'] for s in pack['descriptors'] if s['block'] not in core}
                return propose(pack,gates,sensitivity,max_groups=2,allowed_blocks=allowed)
            engine.GLOBAL_PROPOSAL=local_exchange
        else:engine.GLOBAL_PROPOSAL=propose
        if case.get('mask_compensation')=='activation_ridge':
            from mask_reconstruction import compensate
            def reconstruct(*args):
                report=compensate(*args)
                if dist.get_rank()==0:metrics.setdefault('mask_reconstruction',[]).append(report)
            engine.RECONSTRUCT_MASK=reconstruct
    if full_scope:
        engine.FULL_OPTIMIZER=full_scope.optimizer;engine.FULL_CLIP=full_scope.clip
        engine.FULL_DETACH=full_scope.detach;engine.FULL_GRADIENTS=full_scope.gradients
    engine.train(SimpleNamespace(beta=case.get('intervention_beta',.25),lr=case.get('learning_rate',2e-5),
      final_steps=case.get('final_steps',4 if case.get('native_endpoint') else 160),
      max_seconds=case.get('recovery_time_budget_seconds',1800)))
    if int(os.environ['RANK'])==0:
        path=engine.OUT/'exports/loopprune_recovered.pt';meta=json.loads(path.with_suffix('.json').read_text())
        if case.get('recovery_time_budget_seconds'):
            assert 32<=meta['accepted_steps']<=32+case['final_steps']
            assert meta['computed_steps']==meta['accepted_steps']+16
        else:
            expected=(12,16) if case.get('native_endpoint') else (32+case.get('final_steps',160),48+case.get('final_steps',160))
            assert (meta['accepted_steps'],meta['computed_steps'])==expected
        assert abs(meta['actual_parameter_pruning_rate']-case['rate'])<.001
        meta.update(metrics)
        if full_scope:meta.update(full_scope.report())
        if native:meta.update(native.report())
        if endpoint:meta.update(endpoint.report())
        if state_smoothing:meta.update(state_smoothing.report())
        if hidden_matching:meta.update(hidden_matching.report())
        if relation_matching:meta.update(relation_matching.report())
        if prefix_matching:meta.update(prefix_matching.report())
        if recovery_schedule:meta.update(recovery_schedule.report())
        if loop_ema_bank:
            meta.update(loop_ema_bank.report())
            meta['loop_ema_helper_sha256']=hashlib.sha256(Path(__file__).with_name('loop_ema_bank.py').read_bytes()).hexdigest()
        meta.update(case=case,model='b16',method_version=common.VERSION,loop_count=4,
          target_parameter_pruning_rate=case['rate'],full_rerun=True,prior_result_reused=False,
          optimizer_snapshot_isolation=True,reference_algorithm_sha256=hashlib.sha256(source_path.read_bytes()).hexdigest(),
          executed_engine_sha256=hashlib.sha256(source.encode()).hexdigest(),
          training_wrapper_sha256=hashlib.sha256(open(__file__,'rb').read()).hexdigest(),
          fixed_update_budget=not bool(case.get('recovery_time_budget_seconds')),training_variant=case['variant'],local_state_weight=1.0 if case['variant']=='local_stratified' else 0.0,
          mask_policy=case.get('mask_policy','within_layer_channel_exchange'),
          mask_refinement=case.get('mask_refinement','within_layer_core_channel_exchange'),
          mask_compensation=case.get('mask_compensation','none'),
          intermediate_exit_weight=.25 if case['variant']=='exit_match' else 0.0,
          replay_flow_conditional_weight=.02 if case['variant']=='replay_flow' else 0.0,
          guided_error_relative_weight=8 if case['variant']=='guidance' else 1,
          direct_original_initializer=True,continuation=False,benchmark_labels_used_for_selection=False,
          implementation='Four-round joint loop-intervention pruning/recovery; exploratory noise coverage or local loop-state matching',
          training_time_support='original logit-normal' if case['variant']=='original' else '50% original logit-normal + 50% stratified [0.02,0.98]' if case['variant'] in ['mixture','replay_flow'] else [.02,.98])
        dest=common.OUT/'exports'/f"{case['id']}.pt";tmp=dest.with_suffix('.tmp')
        shutil.copyfile(path,tmp);tmp.replace(dest);common.write(dest.with_suffix('.json'),meta)
        print('EXPLORATION_TRAIN_COMPLETE',case['id'],meta['restore_function_seconds'],flush=True)

if __name__=='__main__':main()
