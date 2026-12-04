# SDXSv3 Deployment

[← Back to README](../README.md) · [Assets](assets.md) · [Method](method.md) · [Evaluation](evaluation.md)

The diffusion worker adapters use the benchmark's native worker APIs. Through `loopprune deploy`, the same compact or sparse checkpoint, prompt, initial noise and Euler schedule enter one of the three backends. Each result directory records the output latents, wall time and allocated GPU memory.

- **PyTorch** calls the native SDXSv3 transformer and its scheduler. Use the main model environment.
- **vLLM-Omni** registers the SDXSv3 pipeline and invokes the framework's `GPUWorker`. The adapter targets vLLM-Omni 0.11.0rc1.
- **SGLang Diffusion** registers a composed pipeline and runs a denoising stage inside SGLang's `GPUWorker`. The adapter targets SGLang 0.5.6.post2.

Install each backend in a separate Python 3.11 environment and keep its CUDA and PyTorch requirements together. Install the LoopPrune package and the native model dependencies in that environment.

```bash
python3.11 -m venv .venv-omni
.venv-omni/bin/python -m pip install 'vllm-omni==0.11.0rc1'
.venv-omni/bin/python -m pip install -e '.[models,runtime]'

python3.11 -m venv .venv-sglang
.venv-sglang/bin/python -m pip install 'sglang[diffusion]==0.5.6.post2'
.venv-sglang/bin/python -m pip install -e '.[models,runtime]'
```

Example for an SDXSv3 2:4 export on one CUDA GPU.

```bash
.venv-omni/bin/loopprune deploy --assets "$ASSETS" --checkpoint "$SDXS_2OF4" \
  --backend vllm --kernel cusparselt --batch 16 --resolution 768 --output ./runs/sdxs-vllm
.venv-sglang/bin/loopprune deploy --assets "$ASSETS" --checkpoint "$SDXS_2OF4" \
  --backend sglang --kernel cusparselt --batch 16 --resolution 768 --output ./runs/sdxs-sglang
```

The portable runner supports standard BF16 projection kernels, PyTorch's cuSPARSELt path for an exact 2:4 export, and CSR for unstructured exports. Exact 2:4 execution requires compatible weight shapes and a CUDA installation with sparse tensor support. The paper's latency uses the tuned H20 fused-kernel and CUDA graph configuration. The worker runner here provides portable measurements, and its timings differ from that configuration. The cuSPARSELt plan search and grouped packing source are available separately under `src/loopprune/resources/kernels`.

The SDXSv3 deployment output is a packed denoising latent. The `generate` entry point also runs text encoding and image decoding when producing images for evaluation. [vLLM-Omni release](https://pypi.org/project/vllm-omni/0.11.0rc1/) · [SGLang documentation](https://docs.sglang.io/)


## Low-level kernel helpers

The grouped input packer builds with a C++17 compiler. To also build the cuSPARSELt search helper, install the CUDA toolkit and the cuSPARSELt development package, then set `CUDA_HOME` and `CUSPARSELT_ROOT` to their installation directories.

```bash
export LOOPPRUNE_KERNEL_DIR="$PWD/build/kernels"
bash src/loopprune/resources/kernels/build.sh "$LOOPPRUNE_KERNEL_DIR"
```

The standalone cuSPARSELt helper accepts BF16 matrix buffers and selects a plan for a supplied shape. The portable `--kernel cusparselt` worker uses PyTorch's cuSPARSELt integration.
