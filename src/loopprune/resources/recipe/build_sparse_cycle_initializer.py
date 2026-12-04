"""Fresh weight-wise cycle saliency and constrained OBS on native B/16 states."""
import argparse,copy,hashlib,json,os,time
from pathlib import Path
from common import install,FIT_IDS,DIAGNOSTIC_IDS
common=install()

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def compensate(weight,H,keep):
    """Sequential fixed-support OBS; all selected counts remain exact."""
    import torch
    W=weight.float().clone();H=H.float().clone()
    dead=H.diagonal()==0;H[dead,dead]=1;W[:,dead]=0
    H.diagonal().add_(.01*H.diagonal().mean().clamp_min(1e-6))
    inv=torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)),upper=True)
    for start in range(0,W.shape[1],128):
        end=min(start+128,W.shape[1]);block=W[:,start:end].clone();errors=torch.zeros_like(block)
        for j in range(end-start):
            q=block[:,j].clone();q.masked_fill_(~keep[:,start+j],0)
            e=(block[:,j]-q)/inv[start+j,start+j]
            block[:,j:].add_(-e[:,None]*inv[start+j,start+j:end][None,:]);block[:,j]=q;errors[:,j]=e
        W[:,start:end]=block
        W[:,end:].add_(-errors@inv[start:end,end:])
    W.masked_fill_(~keep,0)
    assert torch.isfinite(W).all()
    return W

def main():
    import torch
    import torch.distributed as dist
    from looped_dit.pipeline import load_model
    from native_windows import NativeWindows
    from guided_jacobian import probe_loss
    from diagnostic import evaluate
    parser=argparse.ArgumentParser();parser.add_argument('--case',required=True);case=common.case_by_id(parser.parse_args().case)
    assert case['model']=='b16' and case['kind']=='sparse' and case['frozen_method']
    dest=common.initializer(case);meta=dest.with_suffix('.json')
    if dest.exists() or meta.exists():
        assert dest.exists() and meta.exists();old=json.loads(meta.read_text())
        assert old['passed'] and old['case']==case and old['initializer_sha256']==sha(dest) and old['source_sha256']==sha(__file__)
        return
    torch.cuda.set_device(int(os.environ['LOCAL_RANK']));torch.backends.cuda.matmul.allow_tf32=False;dist.init_process_group('nccl')
    rank,world=dist.get_rank(),dist.get_world_size();assert world==8
    started=time.monotonic();teacher,_=load_model(common.ROOT/'checkpoints/Looped-DiT-B16/looped-dit-b16.pt',torch.device('cuda'));teacher.eval().requires_grad_(False)
    schema=torch.load((common.PAPER/case['schema_initializer_relative']).resolve(),map_location='cpu',weights_only=True,mmap=True)
    names=sorted(schema['weights']);encoded=torch.load(common.OUT/'data/encoded.pt',map_location='cpu',weights_only=True)
    cohort=FIT_IDS+DIAGNOSTIC_IDS;text=encoded['text'][cohort].cuda();masks=encoded['mask'][cohort].cuda();cache=NativeWindows()
    coherent={};variation={};moment={};mass={};sums={};squares={};visits={};handles=[];collect_moments=[True]
    current_mask=[None];probes=0
    for name in names:
        module=teacher.get_submodule(name);shape=module.weight.shape
        coherent[name]=torch.zeros(shape,device='cuda');variation[name]=torch.zeros_like(coherent[name])
        moment[name]=torch.zeros(shape[1],shape[1],device='cuda');mass[name]=torch.zeros((),device='cuda')
        def hook(module,args,output,name=name):
            x=args[0];visits[name]=visits.get(name,0)+1
            if collect_moments[0]:
                with torch.no_grad(),torch.autocast('cuda',enabled=False):
                    if '.txt_' in name:
                        valid=current_mask[0].bool();assert valid.shape==x.shape[:2]
                        f=x.detach().reshape(-1,x.shape[-1]).float();w=1+15*valid.reshape(-1).float()
                        moment[name].add_(f.T@(f*w[:,None]));mass[name].add_(w.sum())
                    else:
                        positions=torch.linspace(0,x.shape[1]-1,min(32,x.shape[1]),device=x.device).long();f=x.detach()[:,positions].reshape(-1,x.shape[-1]).float()
                        moment[name].add_(f.T@f);mass[name].add_(len(f))
            def backward(gradient):
                with torch.no_grad(),torch.autocast('cuda',enabled=False):
                    g=(gradient.detach().reshape(-1,gradient.shape[-1]).float().T@x.detach().reshape(-1,x.shape[-1]).float())*module.weight.float()
                    sums[name].add_(g);squares[name].add_(g.square())
            output.register_hook(backward)
        handles.append(module.register_forward_hook(hook))
    fit=list(range(rank,256,world))
    try:
        for offset in range(0,len(fit),4):
            ids=fit[offset:offset+4]
            for step in (0,25,50,75):
                x=torch.stack([cache.parts[cache.loc[FIT_IDS[i]][0]]['states'][step][cache.loc[FIT_IDS[i]][1]] for i in ids]).cuda()
                xx=torch.cat([x,x]).requires_grad_(True);tt=torch.cat([text[ids],text[ids]]).requires_grad_(True);mm=torch.cat([masks[ids],torch.zeros_like(masks[ids])]);current_mask[0]=mm;visits.clear()
                with torch.autocast('cuda',dtype=torch.bfloat16):prediction=teacher(xx,tt,mm)
                c,u=prediction.detach().float().chunk(2);delta=(c-u).abs().mean(1,keepdim=True);lo=delta.flatten(1).amin(1)[:,None,None,None];hi=delta.flatten(1).amax(1)[:,None,None,None];spatial=1+2*(delta-lo)/(hi-lo+1e-6)
                scale=prediction.new_full((len(ids),1,1,1),max(1-step/100,.05))
                for probe in range(2):
                    sums={k:torch.zeros_like(v) for k,v in coherent.items()};squares={k:torch.zeros_like(v) for k,v in coherent.items()}
                    rng=torch.Generator('cuda').manual_seed(615083+rank+(offset//4*4+step//25)*world+probe*world*1000)
                    loss=probe_loss(prediction,scale,spatial,generator=rng)
                    torch.autograd.grad(loss,(xx,tt),retain_graph=probe==0)
                    for name in names:
                        n=4 if name.startswith('blocks.') and 6<=int(name.split('.')[1])<11 else 1
                        assert visits[name]==n
                        coherent[name].add_(sums[name].square());variation[name].add_((squares[name]-sums[name].square()/n).clamp_min(0))
                    probes+=1
                sums.clear();squares.clear();del prediction,loss,xx,tt
                if rank==0:print('WEIGHT_CYCLE_PROBES',probes,time.monotonic()-started,flush=True)
    finally:
        for handle in handles:handle.remove()
    assert probes==64 and all(p.grad is None for p in teacher.parameters())
    for name in names:
        for value in (coherent[name],variation[name],moment[name],mass[name]):dist.all_reduce(value)
        coherent[name].div_(world*probes);variation[name].div_(world*probes);moment[name].div_(mass[name])
    # Only rank zero constructs and validates the single fresh initializer.
    if rank==0:
        raw={};repaired={};keep_masks={}
        for name in names:
            W=teacher.get_submodule(name).weight;score=coherent[name]+variation[name]
            if case['pattern']=='2of4':
                group=score.reshape(score.shape[0],-1,4);keep=torch.zeros_like(group,dtype=torch.bool);keep.scatter_(-1,group.topk(2,dim=-1).indices,True);keep=keep.reshape_as(score)
            else:
                retained = W.shape[1] - round(W.shape[1] * case['rate'])
                order = score.argsort(dim=1, descending=True)
                keep = torch.zeros_like(score, dtype=torch.bool)
                keep.scatter_(1, order[:, :retained], True)
            raw[name]=(W*keep).detach().cpu();repaired[name]=compensate(W,moment[name],keep).to(W.dtype).cpu();keep_masks[name]=keep.cpu()
        student=copy.deepcopy(teacher)
        images=torch.load(common.OUT/'data/replay.pt',map_location='cpu',weights_only=True)[cohort].cuda()
        diagnostics={}
        for label,weights in [('raw',raw),('reconstructed',repaired)]:
            for name,value in weights.items():student.get_submodule(name).weight.data.copy_(value.cuda())
            diagnostics[label]=evaluate(student,teacher,images,text,masks)
        selected=min(diagnostics,key=lambda key:diagnostics[key]['score']);chosen=raw if selected=='raw' else repaired
        # Keep explicit masks even when a retained compensated entry is numerically zero.
        pack=dict(model='b16',loop_count=4,weights=chosen,masks=keep_masks,case=case)
        dest.parent.mkdir(parents=True,exist_ok=True);tmp=dest.with_suffix('.tmp');torch.save(pack,tmp);tmp.replace(dest)
        common.write(meta,dict(passed=True,case=case,initialized_from_dense_teacher=True,trained_baseline_weights_or_masks_used=False,optimizer_updates=0,
            initializer_sha256=sha(dest),source_sha256=sha(__file__),preparation_seconds=time.monotonic()-started,
            fit_prompts=256,diagnostic_prompts=16,global_gradient_probes=512,native_calibration_steps=[0,25,50,75],
            coherent_plus_dispersion=True,conditional_valid_text_covariance_weight=16,projection_ridge_relative=.01,
            selected_initialization=selected,diagnostics=diagnostics,explicit_masks=True))
    dist.barrier();dist.destroy_process_group()
if __name__=='__main__':main()
