"""Native two-loop replay and exact phase-aware prefix/core/suffix adapters."""
import importlib
import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils import parametrize
from torch.utils.checkpoint import checkpoint

from jr_common import ROOT,OUT,SAMPLERS,write


def detach(value):
    if torch.is_tensor(value):return value.detach()
    if isinstance(value,dict):return {k:detach(v) for k,v in value.items()}
    if isinstance(value,tuple):return tuple(detach(v) for v in value)
    return value


def block_call(block,*args,**kwargs):
    if torch.is_grad_enabled():return checkpoint(block,*args,use_reentrant=False,**kwargs)
    return block(*args,**kwargs)


def native_model(name):
    folder=ROOT/'checkpoints'/('sdxsv3' if name=='sdxsv3' else 'Surjo-Image-Preview')
    sys.path.insert(0,str(folder))
    if name=='sdxsv3':
        from transformer_sdxsv3 import SDXSv3Transformer
        model=SDXSv3Transformer.from_pretrained(str(folder/'transformer'))
    else:
        from modeling_surjo_image_preview import SurjoImagePreviewDiT
        model=SurjoImagePreviewDiT.from_pretrained(str(folder),torch_dtype=torch.bfloat16)
    return model.cuda().bfloat16().eval().requires_grad_(False)


def prefix(model,call,name):
    args,kwargs=call
    if name=='sdxsv3':
        img,context,t,pos,mask=args
        mod=importlib.import_module(parametrize.type_before_parametrizations(model).__module__)
        img=model.first(img)
        t=model.tmlp(mod.temb(t,model.config.tdim,device=img.device,dtype=img.dtype));vec=model.tproj(t)
        txtmask=mod._mask(mask[:,:context.shape[1]])
        context=model.txt_adapter(context) if model.config.text_adapter else model.txtfusion(context,mask=txtmask)
        context=model.txtmlp(context);txtlen,imglen=context.shape[1],img.shape[1]
        x=torch.cat([context,img],1);pad=(-x.shape[1])%256
        if pad:
            x=F.pad(x,(0,0,0,pad));mask=F.pad(mask,(0,pad),value=False);pos=F.pad(pos,(0,0,0,pad))
        mask=mod._mask(mask);freqs=model.posemb(pos)
        for block in model.input_blocks:x=block_call(block,x,vec,freqs,mask)
        return dict(x=x,t=t,vec=vec,freqs=freqs,mask=mask,txtlen=txtlen,imglen=imglen)
    z,t,ctx=args;ctx_mask=kwargs['ctx_mask']
    x=model.x_embed(z.flatten(2).transpose(1,2));temb=model.t_embed(t)
    ctx=model.ctx_mlp(model.ctx_in(ctx))
    rope=(model.rope_cos_h,model.rope_sin_h,model.rope_cos_w,model.rope_sin_w,model.grid)
    for block in model.pre_blocks:x=block_call(block,x,temb,ctx,ctx_mask,rope=rope)
    return dict(x=x,temb=temb,ctx=ctx,ctx_mask=ctx_mask,rope=rope,b=z.shape[0])


def core(model,state,name,n):
    out=state.copy();x=state['x']
    if name=='sdxsv3':
        vec=state['vec']+model.loop_emb[n-1].unsqueeze(0)
        x=model.loop_norms[n-1](x)
        for block in model.mid_blocks:x=block_call(block,x,vec,state['freqs'],state['mask'])
    else:
        for block in model.loop_blocks:x=block_call(block,x,state['temb'],state['ctx'],state['ctx_mask'],rope=state['rope'])
    out['x']=x;return out


def decode(model,state,name):
    x=state['x']
    if name=='sdxsv3':
        for block in model.output_blocks:x=block_call(block,x,state['vec'],state['freqs'],state['mask'])
        return model.last(x,state['t'])[:,state['txtlen']:state['txtlen']+state['imglen']]
    for block in model.post_blocks:x=block_call(block,x,state['temb'],state['ctx'],state['ctx_mask'],rope=state['rope'])
    return model.final(x,state['temb']).transpose(1,2).reshape(state['b'],model.in_ch,model.grid,model.grid)


def rollout(model,call,name,n):
    state=prefix(model,call,name);captured=None
    for r in (1,2):
        if r==n:captured=detach(state)
        state=core(model,state,name,r)
    return decode(model,state,name),captured


def suffix(model,state,name,n):
    for r in range(n+1,3):state=core(model,state,name,r)
    return decode(model,state,name)


def normal(model,call):return model(*call[0],**call[1])


class NativeObjective(nn.Module):
    def __init__(self,student,teacher,name,beta=.25):
        super().__init__();self.student=student;self.name=name;self.beta=beta;self.cfg=SAMPLERS[name]['cfg']
        object.__setattr__(self,'teacher',teacher)

    def forward(self,batch,n):
        calls=batch['calls'];target=[];pred=[];inter=[];inter_target=[]
        for call in calls:
            with torch.no_grad():target.append(normal(self.teacher,call))
            y,state=rollout(self.student,call,self.name,n);pred.append(y)
            with torch.no_grad():inter_target.append(suffix(self.teacher,core(self.teacher,state,self.name,n),self.name,n))
            inter.append(suffix(self.teacher,core(self.student,state,self.name,n),self.name,n))
        if self.name=='sdxsv3':
            tc,tu=[x.float() for x in target];pc,pu=[x.float() for x in pred]
            ic,iu=[x.float() for x in inter];bc,bu=[x.float() for x in inter_target]
            v=(tc-tu).abs().mean(-1,keepdim=True)
        else:
            tu,tc=target[0].float().chunk(2);pu,pc=pred[0].float().chunk(2)
            iu,ic=inter[0].float().chunk(2);bu,bc=inter_target[0].float().chunk(2)
            v=(tc-tu).abs().mean(1,keepdim=True)
        shape=(v.shape[0],)+(1,)*(v.ndim-1)
        lo=v.flatten(1).amin(1).reshape(shape);hi=v.flatten(1).amax(1).reshape(shape)
        weight=1+2*(v-lo)/(hi-lo+1e-6)
        def distance(ac,au,bc,bu):
            ec,eu=ac-bc,au-bu;eg=(eu+self.cfg*(ec-eu))/self.cfg
            return (((ec.square()+eu.square()+eg.square())/3)*weight).mean()/weight.mean()
        full=distance(pc,pu,tc,tu);intervention=distance(ic,iu,bc,bu)
        return full+self.beta*intervention,full.detach(),intervention.detach()


@torch.no_grad()
def prepare(name,rank,world):
    import torch.distributed as dist
    from native_repair import DATA
    from dense_generate import SDXS,Surjo
    dest=OUT/'calibration'/name
    if (dest/'replay.json').exists():return
    dest.mkdir(parents=True,exist_ok=True)
    data=torch.load(DATA/'data.pt',map_location='cpu',weights_only=True)
    ids=list(range(rank,64,world));prompts=[data['prompts'][i] for i in ids];size=len(ids)
    sampler=SDXS() if name=='sdxsv3' else Surjo()
    model=sampler.pipe.transformer if name=='sdxsv3' else sampler.model
    model.eval().requires_grad_(False);torch.manual_seed(48771+rank)
    if name=='sdxsv3':
        pipe=sampler.pipe
        cc,mc=pipe.encode_prompt(prompts,'cuda');cu,mu=pipe.encode_prompt(['']*size,'cuda')
        height=width=512//pipe.vae_scale_factor;cfg=model.config
        latent=torch.randn(size,cfg.channels,height,width,device='cuda',dtype=torch.bfloat16,
          generator=torch.Generator('cuda').manual_seed(48771+rank))
        x=pipe.pack_latents(latent,cfg.patch)
        pos=pipe.prepare_position_ids(size,cc.shape[1],height//cfg.patch,width//cfg.patch,'cuda')
        mc=torch.cat([mc,mc.new_ones(size,x.shape[1])],1);mu=torch.cat([mu,mu.new_ones(size,x.shape[1])],1)
        pipe.scheduler.set_timesteps(28,device='cuda')
        for t in pipe.scheduler.timesteps:
            tt=(t/pipe.scheduler.config.num_train_timesteps).expand(size).to(torch.bfloat16)
            with torch.autocast('cuda',dtype=torch.bfloat16):c=model(x,cc,tt,pos,mc);u=model(x,cu,tt,pos,mu)
            x=pipe.scheduler.step(u+4.5*(c-u),t,x,return_dict=False)[0]
        values=dict(clean=x,context_c=cc,context_u=cu,mask_c=mc,mask_u=mu,pos=pos)
    else:
        tokens=sampler.tok(['']*size+prompts,padding='max_length',truncation=True,max_length=128,return_tensors='pt').to('cuda')
        ctx=sampler.enc(**tokens).last_hidden_state.to(torch.bfloat16);mask=tokens['attention_mask'].to(torch.bfloat16)
        cu,cc=ctx.chunk(2);mu,mc=mask.chunk(2)
        x=torch.randn(size,128,16,16,device='cuda',dtype=torch.bfloat16,generator=torch.Generator('cuda').manual_seed(48771+rank))
        for i in range(50):
            t=torch.full((2*size,),i/50,device='cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):u,c=model(torch.cat([x,x]),t,ctx,ctx_mask=mask,deepsup=False,loop_iters=2).float().chunk(2)
            x=(x+(u+3*(c-u))/50).to(torch.bfloat16)
        values=dict(clean=x,context_c=cc,context_u=cu,mask_c=mc,mask_u=mu)
    torch.save(dict(indices=ids,**{k:v.cpu() for k,v in values.items()}),dest/f'rank{rank}.pt')
    del sampler,model;torch.cuda.empty_cache();dist.barrier()
    if rank==0:
        rows=[torch.load(dest/f'rank{r}.pt',map_location='cpu',weights_only=True) for r in range(world)]
        packed={}
        for key in values:
            shape=(64,*rows[0][key].shape[1:]);tensor=torch.empty(shape,dtype=rows[0][key].dtype)
            for row in rows:
                assert row[key].shape[1:]==tensor.shape[1:],(key,row[key].shape,tensor.shape)
                tensor[row['indices']]=row[key]
            packed[key]=tensor
        torch.save(packed,dest/'replay.pt')
        write(dest/'replay.json',dict(model=name,prompts=64,fit=48,diagnostic=16,teacher='released dense',
          sampler=SAMPLERS[name],seed_formula='48771+rank',world=world,native_velocity_loss_scale=1))
    dist.barrier()


class NativeData:
    def __init__(self,name):
        self.name=name
        self.data={k:v.cuda() for k,v in torch.load(OUT/'calibration'/name/'replay.pt',map_location='cpu',weights_only=True).items()}

    def batch(self,ids,t,noise):
        d=self.data;clean=d['clean'][ids].float();shape=(len(ids),)+(1,)*(clean.ndim-1)
        signal=t.reshape(shape);x=(signal*clean+(1-signal)*noise).to(torch.bfloat16)
        if self.name=='sdxsv3':
            timestep=(1-t).to(torch.bfloat16);pos=d['pos'][ids]
            calls=[((x,d['context_'+branch][ids],timestep,pos,d['mask_'+branch][ids]),{}) for branch in ('c','u')]
        else:
            ctx=torch.cat([d['context_u'][ids],d['context_c'][ids]]);mask=torch.cat([d['mask_u'][ids],d['mask_c'][ids]])
            calls=[((torch.cat([x,x]),torch.cat([t,t]),ctx),dict(ctx_mask=mask,deepsup=False,loop_iters=2))]
        return dict(calls=calls)
