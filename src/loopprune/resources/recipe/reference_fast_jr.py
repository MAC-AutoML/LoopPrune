"""Fast joint mask refinement and shared loop-intervention repair.

This prototype starts from the original30%compact mask, not dense progressive
pruning. Four fixed-budget mask refinements use real short-repair lookahead;
the final recovery uses the same intervention objective. No paper is edited.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time

import torch
from torch import nn
from torch.nn.utils import parametrize

from native_repair import DATA, ROOT, attach_masters, init
from recovery import SOURCES, write

OUT = Path(os.environ.get("JOINT_REPAIR_OUT", Path(__file__).resolve().parents[1] /
                       "experiment_plans/joint_loop_repair_fast_20261105"))
sys.path[:0] = [str(ROOT / "exp"), str(ROOT / "third_party/Looped-DiT")]


def core(model, state):
    img, txt = state
    for block in model.loop_blocks(1):
        img, txt = block(img, txt)
    return img, txt


def rollout(model, x, text, mask, capture):
    txt = torch.where(mask.to(torch.bool)[:, :, None], text, model.mask_token.to(text.dtype))
    img = model.img_embed(x) + model.pos_embed.to(device=x.device, dtype=x.dtype)
    txt = model.txt_embed(txt)
    for block in model.txt_blocks:
        txt = block(txt)
    for block in model.blocks[:model.pre]:
        img, txt = block(img, txt)
    prefix = None
    for n in range(1, 5):
        if n == capture:
            prefix = img.detach(), txt.detach()
        img, txt = core(model, (img, txt))
    return model.decode(img, txt), prefix


def suffix(teacher, state, n):
    for _ in range(4 - n):
        state = core(teacher, state)
    return teacher.decode(*state)


def lift_and_gate(teacher, pack):
    student = copy.deepcopy(teacher)
    state = student.state_dict()
    compact_state = pack["state_dict"]
    with torch.no_grad():
        for name, value in compact_state.items():
            if state[name].shape == value.shape:
                state[name].copy_(value.to(state[name]))
        for spec in pack["descriptors"]:
            keep = [i for i in range(spec["groups"]) if i not in pack["removed"][spec["id"]]]
            for part in spec["layers"]:
                indices = [p * spec["groups"] * part["width"] + j * part["width"] + k
                           for p in range(part["pieces"]) for j in keep for k in range(part["width"])]
                index = torch.tensor(indices, device="cuda")
                name = part["layer"] + ".weight"
                state[name].index_copy_(part["axis"], index, compact_state[name].to(state[name]))
                bias = part["layer"] + ".bias"
                if part["axis"] == 0 and bias in state:
                    state[bias].index_copy_(0, index, compact_state[bias].to(state[bias]))
    gates, handles = {}, []
    for spec in pack["descriptors"]:
        value = torch.ones(spec["groups"], device="cuda", dtype=torch.float32)
        value[pack["removed"][spec["id"]]] = 0
        gate = nn.Parameter(value)
        gates[spec["id"]] = gate
        for projection in spec["projections"]:
            def hook(module, args, gate=gate, width=spec["headsize"]):
                return (args[0] * gate.repeat_interleave(width).to(args[0].dtype),)
            handles.append(student.get_submodule(projection).register_forward_pre_hook(hook))
    return student, gates, handles


class JointObjective(nn.Module):
    def __init__(self, student, teacher, beta):
        super().__init__()
        self.student = student
        object.__setattr__(self, "teacher", teacher)
        self.beta = beta

    def forward(self, x, text, mask, scale, n):
        xx, tt = torch.cat([x, x]), torch.cat([text, text])
        mm = torch.cat([mask, torch.zeros_like(mask)])
        with torch.no_grad():
            target = self.teacher(xx, tt, mm)
        prediction, prefix = rollout(self.student, xx, tt, mm, n)
        with torch.no_grad():
            counterfactual_target = suffix(self.teacher, core(self.teacher, prefix), n)
            tc, tu = target.chunk(2)
            delta = (tc.float() - tu.float()).abs().mean(1, keepdim=True)
            lo, hi = delta.flatten(1).amin(1)[:, None, None, None], delta.flatten(1).amax(1)[:, None, None, None]
            spatial = 1 + 2 * (delta - lo) / (hi - lo + 1e-6)
        counterfactual = suffix(self.teacher, core(self.student, prefix), n)

        def distance(a, b):
            ac, au = a.float().chunk(2); bc, bu = b.float().chunk(2)
            ec, eu = (ac-bc)/scale, (au-bu)/scale
            eg = (eu + 6 * (ec-eu))/6
            return (((ec.square()+eu.square()+eg.square())/3)*spatial).mean()/spatial.mean()

        full, intervention = distance(prediction, target), distance(counterfactual, counterfactual_target)
        return full + self.beta * intervention, full.detach(), intervention.detach()


def load():
    from looped_dit.pipeline import load_model
    teacher, _ = load_model(ROOT / "checkpoints/Looped-DiT-B16/looped-dit-b16.pt", torch.device("cuda"))
    pack = torch.load(SOURCES["loopprune"], map_location="cpu", weights_only=True)
    student, gates, handles = lift_and_gate(teacher, pack)
    data = torch.load(DATA / "data.pt", map_location="cpu", weights_only=True)
    images = torch.load(DATA / "replay.pt", map_location="cpu", weights_only=True).cuda()
    text, masks = data["text"].cuda(), data["mask"].cuda()
    modules, parameters, names = attach_masters(student, (images[:2].float(), text[:2], masks[:2]))
    return teacher, student, gates, handles, pack, images, text, masks, modules, parameters, names


def smoke(args):
    from structural_compact import load_compact
    teacher, student, gates, handles, pack, images, text, masks, modules, parameters, names = load()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        ordinary = student(images[:1].float(), text[:1], masks[:1])
        manual, _ = rollout(student, images[:1].float(), text[:1], masks[:1], 2)
    assert torch.equal(ordinary, manual), "Manual loop execution differs"
    objective = JointObjective(student, teacher, args.beta)
    for n in (1, 4):
        for p in parameters: p.grad = None
        for g in gates.values(): g.grad = None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = objective(images[:1].float(), text[:1], masks[:1], torch.ones(1,1,1,1,device="cuda"), n)
        result[0].backward()
        assert all(p.grad is None for p in teacher.parameters())
        assert any(g.grad is not None and g.grad.abs().sum() > 0 for g in gates.values())
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in parameters)
        print("SMOKE", n, float(result[0]), float(result[1]), float(result[2]), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    write(OUT / "smoke.json", dict(passed=True, manual_forward_exact=True,
          teacher_weights_frozen=True, shared_weight_and_gate_gradients=True,
          intervention_positions=[1,4], initialized_from="LoopPrune initializer"))


def train(args):
    import torch.distributed as dist
    from torch.nn.parallel import DistributedDataParallel
    from structural_compact import compact, load_compact, parameter_count
    start = time.monotonic()
    local = int(os.environ["LOCAL_RANK"]); torch.cuda.set_device(local)
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    assert world == 8
    teacher, student, gates, handles, pack, images, text, masks, modules, parameters, names = load()
    objective = JointObjective(student, teacher, args.beta)
    ddp = DistributedDataParallel(objective, device_ids=[local], broadcast_buffers=False)
    opt = torch.optim.AdamW(parameters, lr=args.lr, betas=(.9,.95), weight_decay=0)
    ema = [p.detach().clone() for p in parameters]
    OUT.mkdir(parents=True, exist_ok=True)
    accepted_steps, computed_steps, rounds = 0, 0, []

    def batch(step, validation=False):
        torch.manual_seed((98771 if validation else 2711) + rank + step * world)
        ids = torch.tensor(data_ids, device="cuda") if validation else torch.randint(48, (4,), device="cuda")
        t = torch.sigmoid(torch.randn(len(ids),device="cuda")*.8-.8)[:,None,None,None]
        scale = (1-t).clamp_min(.05)
        x = images[ids].float()*t + torch.randn_like(images[ids].float())*2*(1-t)
        return x, text[ids], masks[ids], scale

    data_ids = list(range(48+rank*2, 50+rank*2))

    def update(step):
        nonlocal computed_steps
        opt.zero_grad(set_to_none=True)
        for gate in gates.values(): gate.grad = None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            result = ddp(*batch(step), (step-1)%4+1)
        assert torch.isfinite(result[0])
        result[0].backward()
        torch.nn.utils.clip_grad_norm_(parameters, .1)
        for group in opt.param_groups: group["lr"] = args.lr * min(1,step/10)
        opt.step()
        with torch.no_grad():
            for e,p in zip(ema,parameters): e.lerp_(p,.05)
        computed_steps += 1
        return tuple(float(x.detach()) for x in result)

    @torch.no_grad()
    def validation():
        values=[]
        for n in range(1,5):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                values.append(objective(*batch(0,True),n)[0])
        score=torch.stack(values).mean(); dist.all_reduce(score); return float(score/world)

    def capture():
        return ([p.detach().clone() for p in parameters], copy.deepcopy(opt.state_dict()),
                [e.clone() for e in ema], {k:g.detach().clone() for k,g in gates.items()})

    def restore(saved):
        with torch.no_grad():
            for p,w in zip(parameters,saved[0]):p.copy_(w)
            for e,w in zip(ema,saved[2]):e.copy_(w)
            for k,w in saved[3].items():gates[k].copy_(w)
        opt.load_state_dict(saved[1])

    initial_score=validation()
    if rank==0:print("INITIAL",initial_score,flush=True)
    for iteration in range(4):
        sensitivity={k:torch.zeros_like(g) for k,g in gates.items()}
        for _ in range(4):
            accepted_steps+=1; update(accepted_steps)
            for k,g in gates.items():
                if g.grad is not None:sensitivity[k].add_(g.grad.detach())
        for v in sensitivity.values():dist.all_reduce(v);v.div_(world*4)
        base=capture()
        candidates=[];best_state=None;best_score=float("inf")
        for candidate in (0,1):
            restore(base)
            swaps={}
            if candidate:
                with torch.no_grad():
                    for spec in pack["descriptors"]:
                        if spec["kind"]!="channel" or not 6<=spec["block"]<11:continue
                        key=spec["id"];gate=gates[key];score=-sensitivity[key]
                        kept=torch.where(gate>0.5)[0];removed=torch.where(gate<0.5)[0]
                        k=min(8,len(kept),len(removed))
                        drop=kept[score[kept].argsort()[:k]]
                        add=removed[score[removed].argsort(descending=True)[:k]]
                        gate[drop]=0;gate[add]=1
                        swaps[key]=dict(drop=drop.tolist(),add=add.tolist())
            for j in range(4):update(accepted_steps+j+1)
            score=validation()
            candidates.append(dict(candidate=candidate,heldout_joint_loss=score,swaps=swaps))
            if score<best_score:
                best_score=score;best_state=capture();best_candidate=candidate
        restore(best_state);accepted_steps+=4
        row=dict(round=iteration,candidates=candidates,selected=best_candidate,
                 selected_heldout_joint_loss=best_score,accepted_steps=accepted_steps,
                 elapsed_seconds=time.monotonic()-start)
        rounds.append(row)
        if rank==0:
            write(OUT/"mask_selection.json",dict(initial_joint_loss=initial_score,rounds=rounds))
            print("MASK_ROUND",iteration,best_candidate,best_score,time.monotonic()-start,flush=True)
        del base,best_state
    for _ in range(args.final_steps):
        accepted_steps+=1
        values=update(accepted_steps)
        if accepted_steps%10==0:
            if rank==0:print("TRAIN",accepted_steps,values,time.monotonic()-start,flush=True)
            stop=torch.tensor([time.monotonic()-start>args.max_seconds-35],device="cuda",dtype=torch.int)
            dist.broadcast(stop,src=0)
            if int(stop):break
    final_score=validation()
    if rank==0:
        with torch.no_grad():
            for p,e in zip(parameters,ema):p.copy_(e)
            removed={k:torch.where(g.detach()<.5)[0].cpu().tolist() for k,g in gates.items()}
            changes=sum(len(set(removed[k])^set(pack["removed"][k])) for k in removed)
            for module in modules:parametrize.remove_parametrizations(module,"weight",leave_parametrized=True)
            torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.cudnn.allow_tf32=False
            student.requires_grad_(False).float()
            sample=(images[:1].float(),text[:1].float(),masks[:1])
            reference=student(*sample)
            for handle in handles:handle.remove()
            compact(student,pack["descriptors"],removed)
            physical=student(*sample)
            parity=float((reference-physical).norm()/reference.norm().clamp_min(1e-20))
            assert parity<1e-4,parity
            count=parameter_count(student);assert count==pack["compact_parameters"]
            student.bfloat16();pack["removed"]=removed
            pack["state_dict"]={k:v.detach().cpu() for k,v in student.state_dict().items()}
            path=OUT/"exports/loopprune_recovered.pt";path.parent.mkdir(parents=True,exist_ok=True)
            torch.save(pack,path)
            restored,_,_=load_compact(path,require_validated=False)
            with torch.autocast("cuda",dtype=torch.bfloat16):
                live=student(*sample);reloaded=restored(*sample)
            assert torch.equal(live,reloaded)
            report=dict(method="LoopPrune",source=str(SOURCES["loopprune"]),
              implementation="Four fixed30%mask-refinement rounds with actual4stepjoint-repair lookahead; not dense progressive pruning or low-rank GaussNewton",
              accepted_steps=accepted_steps,computed_steps=computed_steps,global_batch=32,gpus=8,
              beta=args.beta,learning_rate=args.lr,fit_prompts=48,validation_prompts=16,
              trainable_parameters=sum(p.numel() for p in parameters),trained_linear_layers=names,
              mask_symmetric_difference=changes,mask_changed=changes>0,
              initial_joint_validation_loss=initial_score,final_joint_validation_loss=final_score,
              compact_parameters=count,dense_parameters=pack["dense_parameters"],
              actual_parameter_pruning_rate=1-count/pack["dense_parameters"],target_parameter_pruning_rate=.3,
              loops=4,training_free=False,restore_function_seconds=time.monotonic()-start,
              maximum_restore_seconds=args.max_seconds,
              export_validation=dict(passed=True,fp32_masked_vs_physical_relative_error=parity,
                                     bf16_reload_exact=True,unchanged_parameter_count=True))
            write(path.with_suffix(".json"),report);print("COMPLETE",json.dumps(report),flush=True)
    dist.barrier();dist.destroy_process_group()


def main():
    p=argparse.ArgumentParser();p.add_argument("command",choices=["smoke","train"])
    p.add_argument("--beta",type=float,default=.25);p.add_argument("--lr",type=float,default=2e-5)
    p.add_argument("--final-steps",type=int,default=160);p.add_argument("--max-seconds",type=float,default=300)
    args=p.parse_args();init();globals()[args.command](args)


if __name__=="__main__":main()
