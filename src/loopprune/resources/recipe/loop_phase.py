"""Budget-paid residual corrections specific to each shared-core loop visit."""
import copy
import json
from pathlib import Path
import types
import torch
from torch import nn

REVISION='loop_phase_residual_v1'

def attach(model,config=None):
    assert model.share_loop_weights and model.num_loops==4
    assert not hasattr(model,'loop_phase_gain')
    width=model.txt_embed.out_features
    config=config or dict(revision=REVISION,loops=4,core_blocks=model.core,width=width,gain_bound=.1,bias_bound=.01)
    assert config['revision']==REVISION and config['width']==width and config['core_blocks']==model.core
    reference=next(model.parameters());shape=(4,model.core,2,width)
    model.register_parameter('loop_phase_gain',nn.Parameter(reference.new_zeros(shape)))
    model.register_parameter('loop_phase_bias',nn.Parameter(reference.new_zeros(shape)))
    original=model.loop_blocks
    def loop_blocks(self,r):
        assert 1<=r<=4
        self._loop_phase=r-1
        return original(r)
    model.loop_blocks=types.MethodType(loop_blocks,model)
    handles=[]
    for block_index,block in enumerate(model.blocks[model.pre:model.pre+model.core]):
        def correct(module,inputs,outputs,k=block_index):
            phase=model._loop_phase
            constants=getattr(model,'_loop_phase_constants',None)
            if constants is None:
                gain=config['gain_bound']*model.loop_phase_gain[phase,k].tanh()
                bias=config['bias_bound']*model.loop_phase_bias[phase,k].tanh()
            else:gain,bias=constants[0][phase,k],constants[1][phase,k]
            return tuple(value+gain[s].to(value.dtype)*(value-inputs[s])+bias[s].to(value.dtype)
                         for s,value in enumerate(outputs))
        handles.append(block.register_forward_hook(correct))
    model._loop_phase_config=config;model._loop_phase_handles=handles
    return config

@torch.no_grad()
def pay_budget_and_attach(student,gates,pack):
    """Pay for all correction parameters by pruning additional MLP channels."""
    config=attach(student);extra=student.loop_phase_gain.numel()+student.loop_phase_bias.numel()
    changes=[];charged=0
    for block in range(student.pre,student.pre+student.core):
        options=[]
        for spec in pack['descriptors']:
            if spec['kind']!='channel' or spec['block']!=block:continue
            gate=gates[spec['id']];kept=torch.where(gate>.5)[0]
            if len(kept)<16:continue
            projection=student.get_submodule(spec['projections'][0]);assert spec['headsize']==1
            score=projection.weight[:,kept].float().square().sum(0)
            selection=score.argsort()[:8];drop=kept[selection]
            cost=0
            for part in spec['layers']:
                layer=student.get_submodule(part['layer']);width=part['pieces']*part['width']
                cost+=8*width*layer.weight.shape[1-part['axis']]
                if part['axis']==0 and layer.bias is not None:cost+=8*width
            options.append((float(score[selection].sum()),spec['id'],drop,cost))
        assert options,block
        _,key,drop,cost=min(options,key=lambda item:(item[0],item[1]))
        gates[key][drop]=0;pack['removed'][key]=torch.where(gates[key]<.5)[0].tolist()
        charged+=cost;changes.append(dict(id=key,extra_removed=drop.tolist(),removed_parameters=cost))
    assert charged>=extra,(charged,extra)
    assert charged-extra<.001*pack['dense_parameters']
    old=pack['compact_parameters'];pack['compact_parameters']=old-charged+extra
    pack['loop_phase_adapter']=config
    report=dict(revision=REVISION,added_parameters=extra,additional_pruned_parameters=charged,
      original_compact_parameters=old,new_compact_parameters=pack['compact_parameters'],
      net_extra_parameters=extra-charged,additional_channel_pruning=changes,
      gain_bound=config['gain_bound'],bias_bound=config['bias_bound'],zero_initialized=True,
      raw_parameter_learning_rate=1e-3)
    return report

def patch(source):
    replacements={
      'def core(model, state):':'def core(model, state, phase=1):',
      'model.loop_blocks(1)':'model.loop_blocks(phase)',
      'img, txt = core(model, (img, txt))':'img, txt = core(model, (img, txt), n)',
      'for _ in range(4 - n):\n        state = core(teacher, state)':
        'for phase in range(n+1,5):\n        state = core(teacher, state, phase)',
      'core(self.teacher, prefix)':'core(self.teacher, prefix, n)',
      'core(self.student, prefix)':'core(self.student, prefix, n)',
    }
    for before,after in replacements.items():
        assert source.count(before)==1,before
        source=source.replace(before,after)
    return source

@torch.no_grad()
def check_parity(model,engine,sample):
    with torch.autocast('cuda',dtype=torch.bfloat16):
        initial=model(*sample).clone()
        model.loop_phase_gain.copy_(torch.linspace(.1,.4,4,device='cuda')[:,None,None,None].expand_as(model.loop_phase_gain))
        model.loop_phase_bias.copy_(torch.linspace(-.2,.2,4,device='cuda')[:,None,None,None].expand_as(model.loop_phase_bias))
        native=model(*sample);manual,_=engine.rollout(model,*sample,2)
        assert torch.equal(native,manual),'Manual phase-aware rollout differs from native model'
        assert not torch.equal(native,initial),'Phase corrections were not executed'
        model.loop_phase_gain.zero_();model.loop_phase_bias.zero_()
        assert torch.equal(model(*sample),initial),'Phase parity probe did not restore initialization'
    return dict(native_manual_bf16_exact_with_nonzero_phase_parameters=True,initialization_restored_exactly=True)

def load_compact(path,device='cuda',dtype=torch.bfloat16,require_validated=True):
    from structural_compact import construct_cpu,compact,parameter_count
    path=Path(path);meta=json.loads(path.with_suffix('.json').read_text()) if require_validated else None
    if meta is not None:
        assert meta['export_validation']['passed']
        assert abs(meta['actual_parameter_pruning_rate']-meta['target_parameter_pruning_rate'])<=.001
    pack=torch.load(path,map_location='cpu',weights_only=True)
    assert pack['model']=='b16' and pack['loop_phase_adapter']['revision']==REVISION
    model,cfg=construct_cpu(pack['model'],pack['config'])
    compact(model,pack['descriptors'],pack['removed']);attach(model,pack['loop_phase_adapter'])
    assert parameter_count(model)==pack['compact_parameters']
    model.load_state_dict(pack['state_dict'],strict=True,assign=True)
    model=model.to(device=device,dtype=dtype).eval().requires_grad_(False)
    model._loop_phase_constants=(model._loop_phase_config['gain_bound']*model.loop_phase_gain.tanh(),
                                 model._loop_phase_config['bias_bound']*model.loop_phase_bias.tanh())
    return model,cfg,pack

def install_loader():
    import structural_compact as module
    if hasattr(module,'_before_loop_phase'):return
    original=module.load_compact;module._before_loop_phase=original
    def select(path,*args,**kwargs):
        metadata=Path(path).with_suffix('.json')
        if metadata.exists() and json.loads(metadata.read_text()).get('loop_phase_recovery'):
            return load_compact(path,*args,**kwargs)
        # Training validates the temporary export before its metadata is written.
        if kwargs.get('require_validated') is False and Path(path).name=='loopprune_recovered.pt':
            pack=torch.load(path,map_location='cpu',weights_only=True)
            if 'loop_phase_adapter' in pack:return load_compact(path,*args,**kwargs)
        return original(path,*args,**kwargs)
    module.load_compact=select
