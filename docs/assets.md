# Asset Layout

[← Back to README](../README.md) · [Method](method.md) · [Evaluation](evaluation.md) · [Deployment](deployment.md)

Use this directory layout under `--assets`. Select only the backbones and judges needed for your run.

```text
assets/
  checkpoints/
    Looped-DiT-B16/looped-dit-b16.pt
    Looped-DiT-B32/looped-dit-b32.pt
    flan-t5-large/
    sdxsv3/
    Surjo-Image-Preview/
    LFM2.5-Encoder-230M/
    FLUX.2-small-decoder-vae/vae/
    geneval-detector/
    mplug-large/
    Qwen2.5-VL-72B-Instruct/
    Qwen3-VL-32B-Thinking/
  data/
    captions_val2014.json
    geneval_evaluation_metadata.jsonl
    benchmarks/
      dpg/questions.jsonl
      tiif/data/
      prism/captions/en/
      corebench/data/
      spatial_geneval/eval/SpatialGenEval_T2I_Prompts.jsonl
      mmdetection/configs/
  third_party/
    Looped-DiT/looped_dit/
```

Example model downloads using the Hugging Face CLI. The SDXSv3 and Surjo snapshots include the native architecture modules used by their official pipelines.

```bash
hf download sensenova/Looped-DiT-B16 --local-dir "$ASSETS/checkpoints/Looped-DiT-B16"
hf download sensenova/Looped-DiT-B32 --local-dir "$ASSETS/checkpoints/Looped-DiT-B32"
hf download google/flan-t5-large --local-dir "$ASSETS/checkpoints/flan-t5-large"
hf download recoilme/sdxsv3 --local-dir "$ASSETS/checkpoints/sdxsv3"
hf download SurjoLabs/Surjo-Image-Preview --local-dir "$ASSETS/checkpoints/Surjo-Image-Preview"
```

Use the LFM2.5 encoder and FLUX.2 VAE specified by the Surjo model card. For SDXSv3, keep the scheduler, transformer and VAE subdirectories from the native checkpoint. For a detector, use the GenEval Mask2Former Swin-S COCO checkpoint and the matching MMDetection configuration.

COCO caption text is read from the public [COCO 2014 annotations](https://cocodataset.org/#download). The fixed cohort records image IDs and caption checksums. [Natively released Looped-DiT backbones](https://huggingface.co/collections/sensenova/looped-dit) · [SDXSv3](https://huggingface.co/recoilme/sdxsv3) · [Surjo](https://huggingface.co/SurjoLabs/Surjo-Image-Preview)
