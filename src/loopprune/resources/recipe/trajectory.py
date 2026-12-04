"""Exact time-step recomputation for full-trajectory mask gradients."""
import torch


def reverse_reconstruction(step,initial,target,steps,scale=1.,clamp_endpoint=True,preserve_rng_state=False):
    """Accumulate parameter gradients without retaining all activation graphs.

    Store detached trajectory states, differentiate endpoint reconstruction, then
    recompute each time step in reverse. Trainable mask parameters receive the
    sum of all time-step contributions. Initial noise and targets remain fixed.
    """
    with torch.no_grad():
        states=[initial.detach()];random_states=[]
        for i in range(steps):
            if preserve_rng_state:
                random_states.append((torch.get_rng_state(),torch.cuda.get_rng_state(initial.device) if initial.is_cuda else None))
            states.append(step(i,states[-1]).detach())
    endpoint=states[-1].detach().requires_grad_(True)
    decoded=endpoint.clamp(-1,1) if clamp_endpoint else endpoint
    loss=(decoded-target).square().mean()*scale
    gradient=torch.autograd.grad(loss,endpoint)[0]
    for i in reversed(range(steps)):
        x=states[i].detach().requires_grad_(True)
        if preserve_rng_state:
            devices=[initial.device.index] if initial.is_cuda else []
            with torch.random.fork_rng(devices=devices):
                cpu_state,cuda_state=random_states[i];torch.set_rng_state(cpu_state)
                if cuda_state is not None:torch.cuda.set_rng_state(cuda_state,initial.device)
                with torch.enable_grad():y=step(i,x)
                torch.autograd.backward(y,gradient)
        else:
            with torch.enable_grad():y=step(i,x)
            torch.autograd.backward(y,gradient)
        gradient=x.grad.detach()
    return loss.detach()


def native_euler_step(model,x,text,mask,index,steps=100):
    ts=torch.linspace(0.,1.,steps+1,device=x.device)
    t0,t1=ts[index],ts[index+1]
    t=torch.full((len(x),),float(t0),device=x.device)
    with torch.autocast('cuda',dtype=text.dtype):
        conditional=model(x,text,mask,num_loops=4)
        unconditional=model(x,text,torch.zeros_like(mask),num_loops=4)
        prediction=unconditional+(conditional-unconditional)*6.
    velocity=(prediction-x)/(1-t[:,None,None,None]).clamp_min(.05)
    return x+velocity*(t1-t0)
