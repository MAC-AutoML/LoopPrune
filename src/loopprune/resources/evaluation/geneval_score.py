"""Official GenEval, sharded over visible GPUs with MMCV's H20-compatible reference op."""
import argparse
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile


def worker():
    import mmcv.ops.multi_scale_deform_attn as msda
    def apply(value,spatial_shapes,level_start_index,sampling_locations,attention_weights,im2col_step):
        return msda.multi_scale_deformable_attn_pytorch(value,spatial_shapes,sampling_locations,attention_weights)
    msda.MultiScaleDeformableAttnFunction.apply=staticmethod(apply)
    root=Path(os.environ.get('LOOPPRUNE_ASSETS',Path(__file__).resolve().parents[1]))
    script=root/'third_party'/'Looped-DiT'/'looped_dit'/'eval'/'geneval'/'evaluate_images.py'
    sys.argv[0]=str(script)
    print('GenEval: official MMCV PyTorch deformable attention on GPU',flush=True)
    runpy.run_path(str(script),run_name='__main__')


def main():
    if os.environ.get('LOOPPRUNE_GENEVAL_WORKER')=='1':
        worker();return
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('imagedir',type=Path)
    parser.add_argument('--outfile',type=Path,default=Path('results.jsonl'))
    args,rest=parser.parse_known_args()
    visible=os.environ.get('CUDA_VISIBLE_DEVICES')
    if visible is None:
        import torch
        devices=list(map(str,range(torch.cuda.device_count())))
    else:
        devices=[x for x in visible.split(',') if x]
    prompts=sorted(p for p in args.imagedir.iterdir() if p.is_dir() and p.name.isdigit())
    if len(devices)<2 or len(prompts)<2:
        worker();return
    devices=devices[:len(prompts)]
    args.outfile.parent.mkdir(parents=True,exist_ok=True)
    parts=args.outfile.parent/(args.outfile.stem+'_shards')
    parts.mkdir(exist_ok=True)
    jobs=[]
    with tempfile.TemporaryDirectory(prefix='loopprune_geneval_') as temp:
        for rank,device in enumerate(devices):
            shard=Path(temp)/str(rank);shard.mkdir()
            own=prompts[rank::len(devices)]
            for prompt in own:(shard/prompt.name).symlink_to(prompt.resolve(),target_is_directory=True)
            output=parts/f'rank{rank}.jsonl'
            log=(parts/f'rank{rank}.log').open('w')
            env={**os.environ,'CUDA_VISIBLE_DEVICES':device,'LOOPPRUNE_GENEVAL_WORKER':'1'}
            cmd=[sys.executable,str(Path(__file__).resolve()),str(shard),'--outfile',str(output),*rest]
            process=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
            jobs.append((rank,process,log,output))
        print(f'GenEval: {len(prompts)} prompts on {len(jobs)} GPUs',flush=True)
        failures=[]
        for rank,process,log,output in jobs:
            rc=process.wait();log.close()
            print(f'GenEval rank {rank} completed, rc={rc}',flush=True)
            if rc:failures.append((rank,rc))
        if failures:raise RuntimeError(f'GenEval scorer workers failed: {failures}')
        rows=[]
        for _,_,_,output in jobs:
            for line in output.read_text().splitlines():
                row=json.loads(line);row['filename']=str(Path(row['filename']).resolve());rows.append(row)
        expected={str(p.resolve()) for folder in prompts for p in (folder/'samples').glob('*.png') if p.stem.isdigit()}
        actual=[r['filename'] for r in rows]
        if len(actual)!=len(expected) or set(actual)!=expected:
            raise RuntimeError(f'GenEval result coverage mismatch: {len(actual)} rows for {len(expected)} images')
        temp_output=args.outfile.with_suffix('.tmp')
        temp_output.write_text(''.join(json.dumps(row)+'\n' for row in rows))
        temp_output.replace(args.outfile)
        print(f'GenEval merged {len(rows)} image judgments',flush=True)

if __name__=='__main__':main()
