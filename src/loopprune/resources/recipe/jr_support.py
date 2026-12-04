"""Fixed-budget channel and weight supports for the same four-round JR engine."""
import copy
import torch
from torch import nn
from torch.nn.utils import parametrize


def is_shared(name,model):
    if model in ['b16','b32']:
        return name.startswith('blocks.') and 6<=int(name.split('.')[1])<11
    return name.startswith('mid_blocks.' if model=='sdxsv3' else 'loop_blocks.')


def is_shared_mlp(name,model):
    if not is_shared(name,model):return False
    if model=='surjo':return name.rsplit('.',1)[-1] in ['mlp_gate','mlp_up','mlp_down']
    return '.mlp.' in name


class StructuralSupport:
    def __init__(self,teacher,pack,model):
        from reference_fast_jr import lift_and_gate
        self.student,self.gates,self.handles=lift_and_gate(teacher,pack)
        self.specs=pack['descriptors'];self.model=model

    def capture(self):return {k:g.detach().bool().cpu().clone() for k,g in self.gates.items()}
    @torch.no_grad()
    def restore(self,state):
        for k,v in state.items():self.gates[k].copy_(v.to(self.gates[k]))
    def removed(self):return {k:torch.where(g.detach()<.5)[0].cpu().tolist() for k,g in self.gates.items()}
    def propose(self,sensitivity):
        out=self.capture();changes=0
        for spec in self.specs:
            key=spec['id']
            if spec['kind']!='channel' or not is_shared(key,self.model):continue
            gate=self.gates[key];score=-sensitivity[key]
            keep=torch.where(gate>.5)[0];gone=torch.where(gate<.5)[0];k=min(8,len(keep),len(gone))
            drop=keep[score[keep].argsort()[:k]];add=gone[score[gone].argsort(descending=True)[:k]]
            out[key][drop.cpu()]=False;out[key][add.cpu()]=True;changes+=2*k
        return out,changes
    def enforce(self,opt,ema,byname):pass
    def close(self):
        for h in self.handles:h.remove()


class MaskWeight(nn.Module):
    def __init__(self,mask):
        super().__init__();object.__setattr__(self,'mask',mask)
    def forward(self,w):return w*self.mask.to(w.dtype)


class SparseSupport:
    def __init__(self,student,teacher,source,case,byname):
        self.student=student;self.teacher=teacher;self.case=case;self.masks={};self.gates={};self.byname=byname
        self.names=sorted(source['weights'])
        with torch.no_grad():
            for name in self.names:
                module=student.get_submodule(name);active=source['weights'][name].ne(0).cuda()
                assert name in byname
                master=byname[name];dense=teacher.get_submodule(name).weight
                master.copy_(torch.where(active,master,dense.float()))
                mutable=is_shared_mlp(name,case['model'])
                mask=nn.Parameter(active.float(),requires_grad=True) if mutable else active
                self.masks[name]=mask
                if mutable:self.gates[name]=mask
                parametrize.register_parametrization(module,'weight',MaskWeight(mask))
        assert self.gates,(case['model'],'No shared-stage MLP weights selected for refinement')
    def capture(self):return {k:g.detach().bool().cpu().clone() for k,g in self.gates.items()}
    @torch.no_grad()
    def restore(self,state):
        for k,v in state.items():self.gates[k].copy_(v.to(self.gates[k]))
    @torch.no_grad()
    def propose(self,sensitivity):
        out={};changes=0
        for name,gate in self.gates.items():
            active=gate.detach()>.5;grad=sensitivity[name]
            if self.case['pattern']=='2of4':
                a=active.reshape(active.shape[0],-1,4);g=grad.reshape_as(a)
                drop=g.masked_fill(~a,float('-inf')).argmax(-1)
                add=g.masked_fill(a,float('inf')).argmin(-1)
                benefit=g.gather(-1,drop[...,None]).squeeze(-1)-g.gather(-1,add[...,None]).squeeze(-1)
                k=min(8,a.shape[1]);groups=benefit.topk(k,dim=1).indices
                rows=torch.arange(a.shape[0],device='cuda')[:,None].expand_as(groups)
                a=a.clone();a[rows,groups,drop[rows,groups]]=False;a[rows,groups,add[rows,groups]]=True
                result=a.reshape_as(active);assert (a.sum(-1)==2).all();changes+=2*rows.numel()
            else:
                k=min(8,int(active.sum(1).amin()),int((~active).sum(1).amin()))
                drop=grad.masked_fill(~active,float('-inf')).topk(k,dim=1).indices
                add=grad.masked_fill(active,float('inf')).topk(k,dim=1,largest=False).indices
                result=active.clone();result.scatter_(1,drop,False);result.scatter_(1,add,True)
                assert torch.equal(result.sum(1),active.sum(1));changes+=2*drop.numel()
            out[name]=result.cpu()
        return out,changes
    @torch.no_grad()
    def enforce(self,opt,ema,byname):
        for name,mask in self.gates.items():
            p=byname[name];keep=mask.detach()>.5;dense=self.teacher.get_submodule(name).weight.float()
            p.copy_(torch.where(keep,p,dense))
            if p in opt.state:
                for key in ['exp_avg','exp_avg_sq']:
                    if key in opt.state[p]:opt.state[p][key].masked_fill_(~keep,0)
            if name in ema:ema[name].copy_(torch.where(keep,ema[name],dense))
    def close(self):pass
    def all_masks(self):return {k:v.detach().bool().cpu() for k,v in self.masks.items()}
