"""Full student optimization with explicit group scales and gradient evidence."""
import torch
from torch import nn
from torch.nn.utils import parametrize

class MasterParameter(nn.Module):
    def __init__(self,value):
        super().__init__();self.master=nn.Parameter(value.detach().float().clone())
    def forward(self,value):return self.master.to(value.dtype)

class FullScope:
    def __init__(self,base_lr=2e-5):
        self.base_lr=base_lr;self.bindings=[];self.parameters=[];self.names=[];self.history=[]
        self.normalize_reuse=False;self.repeat_counts={}
        self.single_use_weight_lr_multiplier=1.
        self.groups={key:[] for key in ['shared_weights','norm_bias','embeddings']}
        self.scales={'shared_weights':1.,'norm_bias':5.,'embeddings':.2}
        self.clip_limits={'shared_weights':.1,'norm_bias':.03,'embeddings':.03}
    def attach(self,model,sample):
        model.requires_grad_(False);used=set();hooks=[]
        for name,module in model.named_modules():
            if isinstance(module,nn.Linear):hooks.append(module.register_forward_pre_hook(lambda m,a,n=name:used.add(n)))
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):reference=model(*sample).clone()
        for hook in hooks:hook.remove()
        original=list(model.named_parameters(remove_duplicate=False));unique={}
        for name,value in original:
            if not value.is_floating_point():continue
            parent,_,attribute=name.rpartition('.');owner=model.get_submodule(parent) if parent else model
            if id(value) not in unique:
                wrapper=MasterParameter(value);unique[id(value)]=wrapper
                self.parameters.append(wrapper.master);self.names.append(name)
                parts=name.split('.')
                in_core=len(parts)>2 and parts[0]=='blocks' and parts[1].isdigit() and model.pre<=int(parts[1])<model.pre+model.core
                self.repeat_counts[id(wrapper.master)]=model.num_loops if in_core else 1
                if name.startswith('loop_phase_') and 'phase' in self.groups:group='phase'
                elif any(token in name for token in ['pos_embed','mask_token','img_embed','txt_embed']):group='embeddings'
                elif attribute=='bias' or 'norm' in name:group='norm_bias'
                else:group='shared_weights'
                self.groups[group].append(wrapper.master)
            parametrize.register_parametrization(owner,attribute,unique[id(value)])
            self.bindings.append((owner,attribute))
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):observed=model(*sample)
        assert torch.equal(reference,observed),'Full-scope initialization changed BF16 execution'
        self.initial_forward_exact=True
        modules=[model.get_submodule(name) for name in sorted(used)]
        return modules,self.parameters,sorted(used)
    def optimizer(self,extra_groups=None):
        assert self.single_use_weight_lr_multiplier>0
        assert not (self.normalize_reuse and self.single_use_weight_lr_multiplier!=1.)
        if not self.normalize_reuse:
            groups=[]
            for name,values in self.groups.items():
                if not values:continue
                if name=='shared_weights' and self.single_use_weight_lr_multiplier!=1.:
                    for repeat in sorted({self.repeat_counts[id(value)] for value in values}):
                        selected=[value for value in values if self.repeat_counts[id(value)]==repeat]
                        multiplier=self.single_use_weight_lr_multiplier if repeat==1 else 1.
                        lr=self.base_lr*self.scales[name]*multiplier
                        groups.append(dict(params=selected,lr=lr,base_lr=lr,group_name=name,repeat_count=repeat))
                else:
                    lr=self.base_lr*self.scales[name]
                    groups.append(dict(params=values,lr=lr,base_lr=lr,group_name=name))
        else:
            groups=[]
            for name,values in self.groups.items():
                for repeat in sorted({self.repeat_counts[id(value)] for value in values}):
                    selected=[value for value in values if self.repeat_counts[id(value)]==repeat]
                    lr=self.base_lr*self.scales[name]/repeat
                    groups.append(dict(params=selected,lr=lr,base_lr=lr,group_name=name,repeat_count=repeat))
        for group in extra_groups or []:
            group=dict(group);group.setdefault('base_lr',group['lr']);groups.append(group)
        return torch.optim.AdamW(groups,betas=(.9,.95),weight_decay=0)
    def clip(self):
        for name,values in self.groups.items():torch.nn.utils.clip_grad_norm_(values,self.clip_limits[name])
    def gradients(self,step):
        if step not in [1,32,192]:return
        groups={}
        for name,values in self.groups.items():
            active=[p for p in values if p.grad is not None]
            norm=float(torch.stack([p.grad.float().square().sum() for p in active]).sum().sqrt()) if active else 0.
            groups[name]=dict(optimizer_slots=sum(p.numel() for p in values),parameters_receiving_gradient=sum(p.numel() for p in active),
                             gradient_l2=norm,base_lr=self.base_lr*self.scales[name],clip_limit=self.clip_limits[name])
            if self.normalize_reuse:
                groups[name]['base_lr_by_repeat']={str(repeat):self.base_lr*self.scales[name]/repeat
                    for repeat in sorted({self.repeat_counts[id(value)] for value in values})}
            elif name=='shared_weights' and self.single_use_weight_lr_multiplier!=1.:
                groups[name]['base_lr_by_repeat']={str(repeat):self.base_lr*self.scales[name]*(self.single_use_weight_lr_multiplier if repeat==1 else 1.)
                    for repeat in sorted({self.repeat_counts[id(value)] for value in values})}
        if torch.distributed.get_rank()==0:
            row=dict(step=step,groups=groups);self.history.append(row);print('FULL_SCOPE_GRADIENTS',row,flush=True)
    def detach(self):
        for owner,attribute in self.bindings:parametrize.remove_parametrizations(owner,attribute,leave_parametrized=True)
    def report(self):
        report=dict(optimizer_scope='all floating student parameters via FP32 masters',
          full_student_parameter_optimization=True,initial_bf16_forward_exact=self.initial_forward_exact,
          teacher_weights_frozen=True,optimizer_parameter_slots_dense_lift=sum(p.numel() for p in self.parameters),
          all_student_parameter_names=self.names,parameter_group_lr_multipliers=self.scales,
          parameter_group_clip_limits=self.clip_limits,gradient_diagnostics=self.history)
        if self.normalize_reuse:
            report.update(reuse_normalized_parameter_learning_rates=True,
              parameter_lr_rule='Role base learning rate divided by shared-core execution count; role-wise gradient clipping unchanged',
              role_parameter_counts_by_repeat={name:{str(repeat):sum(value.numel() for value in values if self.repeat_counts[id(value)]==repeat)
                  for repeat in sorted({self.repeat_counts[id(value)] for value in values})} for name,values in self.groups.items()})
        if self.single_use_weight_lr_multiplier!=1.:
            report.update(single_use_weight_lr_multiplier=self.single_use_weight_lr_multiplier,
              single_use_boost_scope='Single-use weight matrices only; repeated core, norm, bias and embedding learning rates retain the control recipe',
              shared_weight_learning_rates_by_repeat={str(repeat):self.base_lr*self.scales['shared_weights']*(self.single_use_weight_lr_multiplier if repeat==1 else 1.)
                  for repeat in sorted({self.repeat_counts[id(value)] for value in self.groups['shared_weights']})})
        return report
