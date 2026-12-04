"""Move channel budget between layers using shared-loop repair sensitivity."""
import torch
import torch.distributed as dist

@torch.no_grad()
def propose(pack,gates,sensitivity,max_groups=32,allowed_blocks=None):
    swaps={}
    if dist.get_rank()==0:
        buckets={}
        for spec in pack['descriptors']:
            if spec['kind']!='channel':continue
            if allowed_blocks is not None and spec['block'] not in allowed_blocks:continue
            key=spec['id'];gate=gates[key].detach().cpu();score=-sensitivity[key].detach().float().cpu()
            assert torch.isfinite(score).all()
            cost=0
            for part in spec['layers']:
                state=pack['state_dict'];name=part['layer'];weight=state[name+'.weight']
                width=part['pieces']*part['width']
                cost+=width*weight.shape[1-part['axis']]
                if part['axis']==0 and name+'.bias' in state:cost+=width
            bucket=buckets.setdefault(cost,dict(drop=[],add=[]))
            kept=torch.where(gate>.5)[0];removed=torch.where(gate<.5)[0]
            kept=kept[score[kept].argsort()];removed=removed[score[removed].argsort(descending=True)]
            for mode,indices,limit in [('drop',kept,max(0,len(kept)-8)),('add',removed,len(removed))]:
                for offset in range(0,limit-7,8):
                    chunk=indices[offset:offset+8].tolist()
                    bucket[mode].append((float(score[chunk].sum()),key,chunk))
        for cost,bucket in buckets.items():
            drops=sorted(bucket['drop'],key=lambda v:(v[0],v[1],v[2]))
            adds=sorted(bucket['add'],key=lambda v:(-v[0],v[1],v[2]))
            for drop,add in list(zip(drops,adds))[:max_groups]:
                if add[0]<=drop[0]:break
                for mode,row in [('drop',drop),('add',add)]:
                    entry=swaps.setdefault(row[1],dict(drop=[],add=[],parameters_per_channel=cost))
                    entry[mode].extend(row[2])
        assert sum((len(v['add'])-len(v['drop']))*v['parameters_per_channel'] for v in swaps.values())==0
    message=[swaps];dist.broadcast_object_list(message,src=0);swaps=message[0]
    for key,row in swaps.items():
        gates[key][row['drop']]=0;gates[key][row['add']]=1
        assert int((gates[key]>.5).sum())>=8
        assert int((gates[key]<.5).sum())%8==0
    return swaps
