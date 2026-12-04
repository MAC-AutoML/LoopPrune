"""Fixed reserved-COCO teacher agreement. No benchmark prompts or labels."""
import torch

TIMES = (.1, .35, .65, .9)

@torch.no_grad()
def evaluate(student, teacher, images, text, masks, indices=None):
    if indices is None: indices = list(range(256, 272))
    rows = []
    with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
        for ti, t in enumerate(TIMES):
            values = []
            for offset in range(0, len(indices), 4):
                ids = indices[offset:offset+4]
                torch.manual_seed(841213 + 100*ti + offset)
                image = images[ids].float()
                x = image*t + 2*torch.randn_like(image)*(1-t)
                xx, tt = torch.cat([x,x]), torch.cat([text[ids],text[ids]])
                mm = torch.cat([masks[ids], torch.zeros_like(masks[ids])])
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    target = teacher(xx,tt,mm)
                    prediction = student(xx,tt,mm)
                tc,tu = target.float().chunk(2)
                pc,pu = prediction.float().chunk(2)
                delta = (tc-tu).abs().mean(1,keepdim=True)
                lo = delta.flatten(1).amin(1)[:,None,None,None]
                hi = delta.flatten(1).amax(1)[:,None,None,None]
                spatial = 1+2*(delta-lo)/(hi-lo+1e-6)
                ec,eu = (pc-tc)/(1-t), (pu-tu)/(1-t)
                eg = (eu+6*(ec-eu))/6
                value = (((ec.square()+eu.square()+eg.square())/3)*spatial).mean()/spatial.mean()
                assert torch.isfinite(value)
                values.append(float(value))
            rows.append(dict(time=t, loss=sum(values)/len(values)))
    return dict(score=sum(row['loss'] for row in rows)/len(rows), per_time=rows,
                metric='CFG6 spatial-weighted teacher output error, normalized by 1-t',
                reserved_prompt_count=len(indices), noise_seed=841213,
                times=list(TIMES), benchmark_labels_used=False)
