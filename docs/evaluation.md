# Evaluation

[← Back to README](../README.md) · [Assets](assets.md) · [Method](method.md) · [Deployment](deployment.md)

Use the official benchmark files. The generation commands share one export and one seed protocol across the six suites. `--data` can override the prompt path when the benchmark is installed elsewhere.

| CLI | Public benchmark | Prompt count | Judge |
|---|---|---:|---|
| `geneval` | [GenEval](https://github.com/djghosh13/geneval) | 553 | Mask2Former and CLIP, four images per prompt |
| `dpg` | [DPG-Bench](https://huggingface.co/datasets/Jialuo21/DPG-Bench) | 1,065 | mPLUG-large, one image per prompt |
| `tiif` | [TIIF-Bench](https://github.com/A113N-W3I/TIIF-Bench) | 2,538 | Qwen3.8-27B through an OpenAI-compatible judge endpoint, short split |
| `prism` | [PRISM-Bench](https://github.com/rongyaofang/prism-bench) | 700 | Qwen2.5-VL-72B-Instruct, English split |
| `corebench` | [T2I-CoReBench](https://github.com/KwaiVGI/T2I-CoReBench) | 1,080 | Qwen3-VL-32B-Thinking |
| `spatial_geneval` | [SpatialGenEval](https://github.com/AMAP-ML/SpatialGenEval) | 1,230 | Qwen2.5-VL-72B-Instruct, one rollout |

Place the TIIF repository under `assets/data/benchmarks/tiif` and the PRISM repository under `assets/data/benchmarks/prism`. The scorers use their evaluation templates. Place DPG question records under `assets/data/benchmarks/dpg`. The adapter accepts a single benchmark parquet in that directory or a `questions.jsonl` export.

Use eight logical ranks to match the seed schedule. The generation receipt records the checkpoint hash, world size, prompt list fingerprint and generation seed. For each benchmark only the rank owning a prompt writes its images.

```bash
BENCHMARK=geneval
for rank in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES="$rank" loopprune generate --assets "$ASSETS" \
    --model b16 --checkpoint "$CHECKPOINT" --benchmark "$BENCHMARK" \
    --output "$WORK/eval" --rank "$rank" --world-size 8 &
done
wait
```

### Detector and mPLUG environment

The paper scorer uses a separate legacy environment for GenEval and DPG. Install Python 3.10 alongside the main environment.

```bash
python3.10 -m venv .venv-detector
.venv-detector/bin/python -m pip install 'numpy<2' pillow 'setuptools<81'
.venv-detector/bin/python -m pip install torch==2.0.1 torchvision==0.15.2 \
  --index-url https://download.pytorch.org/whl/cu118
.venv-detector/bin/python -m pip install openmim
.venv-detector/bin/mim install 'mmcv==2.0.1' 'mmdet==3.1.0'
.venv-detector/bin/python -m pip install 'open-clip-torch==2.20.0' modelscope \
  pandas pyarrow tqdm einops transformers
```

Install the released mPLUG VQA implementation as used by the [DPG-Bench official evaluator](https://github.com/TencentQQGYLab/ELLA/tree/main/dpg_bench). The local adapter loads the mPLUG checkpoint from `assets/checkpoints/mplug-large`. Pass the detector environment with `--python .venv-detector/bin/python`.

### VLM judges

Use an independent environment with vLLM and the judge dependencies. Supply `--judge-tp` according to the memory and topology of the device. These judge environments can differ from the diffusion serving environment.

```bash
python3.11 -m venv .venv-judge
.venv-judge/bin/python -m pip install vllm Pillow pandas pyarrow scipy tqdm transformers qwen-vl-utils
loopprune score --assets "$ASSETS" --output "$WORK/eval" --benchmark spatial_geneval \
  --python .venv-judge/bin/python --judge-tp 4
```

For TIIF, start the exact judge checkpoint as an OpenAI-compatible service. Use a local endpoint and a served name matching the judge.

```bash
.venv-judge/bin/python -m vllm.entrypoints.openai.api_server \
  --model "$TIIF_JUDGE_CHECKPOINT" --served-model-name Qwen3.8-27B \
  --host 127.0.0.1 --port 8000 --tensor-parallel-size 4 --max-model-len 16384 \
  --reasoning-parser qwen3 --default-chat-template-kwargs '{"enable_thinking":false}'
```

```bash
loopprune score --assets "$ASSETS" --output "$WORK/eval" --benchmark tiif \
  --python .venv-judge/bin/python --judge-endpoint http://127.0.0.1:8000/v1
```

`LOOPPRUNE_JUDGE_API_KEY` is optional for an authenticated judge endpoint. The six output summaries record one checkpoint identity. Keep any local tokens and benchmark outputs outside the source tree.
