---
name: vllm-xpu-dev
description: >-
  Develop, debug, and benchmark vLLM on Intel XPU. Use when: adding or fixing
  XPU support in vllm/worker/xpu_*; debugging model inference failures on XPU;
  running vLLM benchmarks with Intel GPU; fixing dtype/attention compatibility
  issues between vLLM model configs and Intel hardware; or contributing a PR
  to vllm-project/vllm targeting XPU backend.
---

# vLLM Intel XPU Development

## Key files

| File | Purpose |
|---|---|
| `vllm/worker/xpu_worker.py` | XPU worker process |
| `vllm/worker/xpu_model_runner.py` | Model execution on XPU |
| `vllm/executor/xpu_executor.py` | XPU executor |
| `vllm/attention/backends/ipex_attn.py` | IPEX attention backend |
| `vllm/platforms/xpu.py` | Platform capability detection |

## Run vLLM on XPU

```bash
# Source oneAPI first
source /opt/intel/oneapi/setvars.sh

# Install with XPU support
pip install vllm --extra-index-url https://download.pytorch.org/whl/xpu

# Serve a model on XPU
python -m vllm.entrypoints.openai.api_server \
    --model meta-llama/Llama-2-7b-hf \
    --device xpu \
    --dtype bfloat16
```

## Run benchmarks

```bash
# Throughput benchmark
python benchmarks/benchmark_throughput.py \
    --backend vllm \
    --model meta-llama/Llama-2-7b-hf \
    --device xpu \
    --dtype bfloat16 \
    --num-prompts 1000

# Latency benchmark
python benchmarks/benchmark_latency.py \
    --model meta-llama/Llama-2-7b-hf \
    --device xpu \
    --dtype bfloat16

# Compare XPU vs CPU:
for device in cpu xpu; do
    python benchmarks/benchmark_throughput.py --device $device ... 2>&1 | tee results_$device.txt
done
```

## Systematic XPU failure triage (start here)

When you hit an unknown failure:

1. **Minimise:** `pytest tests/test_<component>.py::test_<name> -v --device xpu`
2. **XPU vs framework:** swap `--device cpu` — does it pass? If yes, problem is XPU-specific.
3. **Check versions:** `python -c "import torch, vllm; print(torch.__version__, vllm.__version__)"`
4. **Full traceback:** run with `python -u` (unbuffered); grep for `xpu`, `ipex`, `oneapi`, `sycl`
5. **Isolate in 10 lines:** device-state contamination is common — a minimal repro script often reveals the root cause and is required for a useful bug report

## Debug common XPU failures

**dtype mismatch:**
```python
# vLLM defaults fp16 on some paths; XPU prefers bf16
python -m vllm.entrypoints.openai.api_server --dtype bfloat16 ...
# or force:
--enforce-eager  # disables CUDA graphs, helps isolate issues
```

**Attention backend:**
```python
# Force IPEX attention (default for XPU):
VLLM_ATTENTION_BACKEND=IPEX python -m vllm ...
# If IPEX not available, falls back to TORCH_SDPA
VLLM_ATTENTION_BACKEND=TORCH_SDPA python -m vllm ...
```

**KV cache allocation failure:**
```bash
# Reduce GPU memory utilization fraction:
--gpu-memory-utilization 0.7  # default 0.9
```

**OOM on XPU:**
```bash
--max-num-batched-tokens 2048   # reduce from default
--max-num-seqs 64               # reduce concurrent sequences
```

## Add XPU support to a new model/feature

1. Check `vllm/platforms/xpu.py::XPUPlatform` — add capability flag if needed
2. In the worker/model_runner, guard XPU-specific paths with
   `current_platform.is_xpu()`
3. Test with `pytest tests/test_<feature>.py --device xpu`
4. vLLM CI runs Linux CUDA by default — tag your PR with `xpu` label to
   get XPU CI runners (requires maintainer)

## Contributing to vllm-project/vllm

vLLM uses `ruff`, `mypy`, `isort`. Before pushing:
```bash
pip install -e ".[lint]"
ruff check vllm/worker/xpu_*.py
mypy vllm/worker/xpu_worker.py
```

PR checklist: describe the XPU-specific change, include benchmark numbers
if perf-related, tag `@vllm-bot run xpu tests` in a comment to trigger XPU CI.

## Anti-patterns

- Testing only on CUDA and assuming XPU works — attention backends differ
- Using `torch.cuda.*` APIs in XPU codepaths — use `torch.xpu.*` equivalents
- Forgetting `--enforce-eager` when debugging — CUDA graphs hide failures
- Running without oneAPI sourced — SYCL device init silently fails
