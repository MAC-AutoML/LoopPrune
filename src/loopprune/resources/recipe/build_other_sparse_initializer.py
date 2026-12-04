"""Weight-wise invocation calibration on each model's unchanged native states."""
import argparse,copy,hashlib,json,os,time
from pathlib import Path
from common import install
common=install()

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    import torch
    import torch.distributed as dist
    from native_states import NativeStates,teacher as load_teacher
    from build_sparse_cycle_initializer import compensate
    parser=argparse.ArgumentParser();parser.add_argument('--case',required=True);case=common.case_by_id(parser.parse_args().case);name=case['model']
    assert name in ['b32','sdxsv3','surjo'] and case['kind']=='sparse' and case['frozen_method']
    assert common.paper_ready()['active_model']==name
    dest=common.initializer(case);meta=dest.with_suffix('.json')
    if dest.exists() or meta.exists():
        assert dest.exists() and meta.exists();old=json.loads(meta.read_text());assert old['passed'] and old['case']==case and old['source_sha256']==sha(__file__) and old['initializer_sha256']==sha(dest);return
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']));torch.backends.cuda.matmul.allow_tf32=False;dist.init_process_group('nccl');rank=dist.get_rank();assert dist.get_world_size()==8
    started=time.monotonic();teacher=load_teacher(name);cache=NativeStates(name)
    schema=torch.load((common.PAPER/case['schema_initializer_relative']).resolve(),map_location='cpu',weights_only=True,mmap=True);names=sorted(schema['weights'])
    from jr_support import is_shared
    count={key:case['loops'] if is_shared(key,name) else 1 for key in names}
    coherent={};variation={};moments={};mass={};visits={};phase_grads={};handles=[];branch=[None];probes=0
    for key in names:
        module=teacher.get_submodule(key);shape=module.weight.shape
        coherent[key]=torch.zeros(shape,device='cuda');variation[key]=torch.zeros_like(coherent[key]);moments[key]=torch.zeros(shape[1],shape[1],device='cuda');mass[key]=torch.zeros((),device='cuda')
        def hook(module,args,output,key=key):
            x=args[0];phase=visits.get(key,0)%count[key];visits[key]=visits.get(key,0)+1
            with torch.no_grad(),torch.autocast('cuda',enabled=False):
                if name=='b32' and '.txt_' in key:
                    valid=torch.cat([cache.mask[cache.current_ids],torch.zeros_like(cache.mask[cache.current_ids])]).bool();features=x.detach().reshape(-1,x.shape[-1]).float();weights=1+15*valid.reshape(-1).float()
                elif name=='sdxsv3':
                    ids=cache.current_ids;textlen=cache.data['context_c'].shape[1];imagelen=cache.data['clean'].shape[1]
                    imagepos=torch.linspace(textlen,textlen+imagelen-1,min(32,imagelen),device=x.device).long()
                    pos=torch.cat([torch.arange(textlen,device=x.device),imagepos,torch.arange(textlen+imagelen,x.shape[1],device=x.device)])
                    features=x.detach()[:,pos].reshape(-1,x.shape[-1]).float();weights=torch.ones(len(x),len(pos),device=x.device)
                    if branch[0]=='c':weights[:,:textlen].add_(15*cache.data['mask_c'][ids,:textlen].float())
                    weights=weights.reshape(-1)
                elif name=='surjo' and x.shape[1]==cache.data['context_c'].shape[1]:
                    ids=cache.current_ids;valid=torch.cat([torch.zeros_like(cache.data['mask_u'][ids]),cache.data['mask_c'][ids]]).bool();features=x.detach().reshape(-1,x.shape[-1]).float();weights=1+15*valid.reshape(-1).float()
                else:
                    pos=torch.linspace(0,x.shape[1]-1,min(32,x.shape[1]),device=x.device).long();features=x.detach()[:,pos].reshape(-1,x.shape[-1]).float();weights=torch.ones(len(features),device=x.device)
                moments[key].add_(features.T@(features*weights[:,None]));mass[key].add_(weights.sum())
            def backward(gradient):
                with torch.no_grad(),torch.autocast('cuda',enabled=False):
                    g=(gradient.detach().reshape(-1,gradient.shape[-1]).float().T@x.detach().reshape(-1,x.shape[-1]).float())*module.weight.float();phase_grads[key][phase].add_(g)
            output.register_hook(backward)
        handles.append(module.register_forward_hook(hook))
    def forward(model,batch,grad=False):
        if name=='b32':
            x,text,mask,scale=batch;xx=torch.cat([x,x]);tt=torch.cat([text,text]);mm=torch.cat([mask,torch.zeros_like(mask)])
            if grad:xx.requires_grad_(True);tt.requires_grad_(True)
            return model(xx,tt,mm),(xx,tt),scale
        outputs=[];leaves=[]
        for i,(args,kwargs) in enumerate(batch['calls']):
            args=list(args)
            if grad:
                for j in ([0,1] if name=='sdxsv3' else [0,2]):args[j]=args[j].detach().requires_grad_(True);leaves.append(args[j])
            branch[0]='c' if i==0 else 'u';outputs.append(model(*args,**kwargs))
        if name=='surjo':u,c=outputs[0].chunk(2);outputs=[c,u]
        return torch.cat(outputs),tuple(leaves),1.
    batch_size=4 if name=='b32' else 1
    fit=list(range(rank,256,8))
    try:
        for offset in range(0,len(fit),batch_size):
            ids=torch.tensor(fit[offset:offset+batch_size],device='cuda')
            for step in cache.calibration:
                batch=cache.at(ids,step);visits.clear()
                with torch.autocast('cuda',dtype=torch.bfloat16):prediction,leaves,scale=forward(teacher,batch,True)
                c,u=prediction.detach().float().chunk(2);v=(c-u).abs().mean(-1 if name=='sdxsv3' else 1,keepdim=True);shape=(len(v),)+(1,)*(v.ndim-1);lo=v.flatten(1).amin(1).reshape(shape);hi=v.flatten(1).amax(1).reshape(shape);spatial=1+2*(v-lo)/(hi-lo+1e-6)
                for probe in range(2):
                    phase_grads={key:[torch.zeros_like(coherent[key]) for _ in range(count[key])] for key in names}
                    generator=torch.Generator('cuda').manual_seed(615083+rank+(offset*4+cache.calibration.index(step))*8+probe*8000)
                    pc,pu=prediction.float().chunk(2);guided=(pu+common.SAMPLERS[name]['cfg']*(pc-pu))/common.SAMPLERS[name]['cfg'];signs=[torch.empty_like(pc).bernoulli_(.5,generator=generator).mul_(2).sub_(1) for _ in range(3)]
                    loss=((pc*signs[0]+pu*signs[1]+guided*signs[2])*(spatial/spatial.mean()).sqrt()/scale).sum()/(3*pc.numel())**.5
                    torch.autograd.grad(loss,leaves,retain_graph=probe==0,allow_unused=True)
                    for key in names:
                        assert visits[key]==count[key]*(2 if name=='sdxsv3' else 1),(key,visits[key],count[key])
                        total=sum(phase_grads[key]);energy=sum(g.square() for g in phase_grads[key]);coherent[key].add_(total.square());variation[key].add_((energy-total.square()/count[key]).clamp_min(0))
                    probes+=1
                phase_grads.clear();del prediction,loss,leaves,batch
                if rank==0:print('NATIVE_WEIGHT_PROBES',name,probes,time.monotonic()-started,flush=True)
    finally:
        for handle in handles:handle.remove()
    assert all(p.grad is None for p in teacher.parameters())
    for key in names:
        for value in (coherent[key],variation[key],moments[key],mass[key]):dist.all_reduce(value)
        coherent[key].div_(8*probes);variation[key].div_(8*probes);moments[key].div_(mass[key])
    if rank==0:
        raw={};reconstructed={};masks={}
        for key in names:
            W=teacher.get_submodule(key).weight;score=coherent[key]+variation[key]
            if case['pattern']=='2of4':
                group=score.reshape(score.shape[0],-1,4);keep=torch.zeros_like(group,dtype=torch.bool);keep.scatter_(-1,group.topk(2,-1).indices,True);keep=keep.reshape_as(score)
            else:
                counts=torch.full((W.shape[0],),W.shape[1]-round(W.shape[1]*case['rate']),dtype=torch.long,device=W.device);order=score.argsort(1,descending=True);keep=torch.zeros_like(score,dtype=torch.bool);keep.scatter_(1,order,torch.arange(score.shape[1],device='cuda')[None,:]<counts[:,None])
            masks[key]=keep.cpu();raw[key]=(W*keep).cpu();reconstructed[key]=compensate(W,moments[key],keep).to(W.dtype).cpu()
        student=copy.deepcopy(teacher);diagnostics={}
        for label,weights in [('raw',raw),('reconstructed',reconstructed)]:
            for key,W in weights.items():student.get_submodule(key).weight.data.copy_(W.cuda())
            if name=='b32':
                from diagnostic import evaluate
                diagnostics[label]=evaluate(student,teacher,cache.images,cache.text,cache.mask)
            else:
                from model_data import NativeData
                data=NativeData(name);values=[]
                for ti,t in enumerate([.1,.35,.65,.9]):
                    for offset in range(256,272,4):
                        torch.manual_seed(841213+100*ti+offset-256);ids=torch.arange(offset,offset+4,device='cuda');clean=data.data['clean'][ids].float();batch=data.batch(ids,torch.full((4,),t,device='cuda'),torch.randn_like(clean));
                        with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16):target,_,_=forward(teacher,batch);actual,_,_=forward(student,batch)
                        tc,tu=target.float().chunk(2);pc,pu=actual.float().chunk(2);v=(tc-tu).abs().mean(-1 if name=='sdxsv3' else 1,keepdim=True);shape=(len(v),)+(1,)*(v.ndim-1);lo=v.flatten(1).amin(1).reshape(shape);hi=v.flatten(1).amax(1).reshape(shape);w=1+2*(v-lo)/(hi-lo+1e-6);ec=pc-tc;eu=pu-tu;eg=(eu+common.SAMPLERS[name]['cfg']*(ec-eu))/common.SAMPLERS[name]['cfg'];values.append(float((((ec.square()+eu.square()+eg.square())/3)*w).mean()/w.mean()))
                diagnostics[label]=dict(score=sum(values)/len(values),times=[.1,.35,.65,.9],noise_seed=841213,reserved_prompt_count=16)
        choice=min(diagnostics,key=lambda key:diagnostics[key]['score']);weights=raw if choice=='raw' else reconstructed
        pack=dict(model=name,loop_count=case['loops'],weights=weights,masks=masks,case=case);dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_suffix('.tmp');torch.save(pack,tmp);tmp.replace(dest)
        common.write(meta,dict(passed=True,case=case,initialized_from_dense_teacher=True,trained_baseline_weights_or_masks_used=False,optimizer_updates=0,
            initializer_sha256=sha(dest),source_sha256=sha(__file__),preparation_seconds=time.monotonic()-started,fit_prompts=256,diagnostic_prompts=16,
            global_gradient_probes=8*probes,calibration_batch_per_gpu=batch_size,native_calibration_steps=cache.calibration,
            conditional_valid_text_covariance_weight=16,coherent_plus_dispersion=True,projection_ridge_relative=.01,selected_initialization=choice,diagnostics=diagnostics,explicit_masks=True))
    dist.barrier();dist.destroy_process_group()
if __name__=='__main__':main()
