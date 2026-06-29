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

## Triton attention kernels: where tile sizes are set

vLLM's Triton attention kernels live in `vllm/v1/attention/ops/`
(`triton_unified_attention.py`, `triton_prefill_attention.py`,
`triton_decode_attention.py`, `prefix_prefill.py`, `xpu_mla_sparse.py`). Each
sets its query/KV tile size (`BLOCK_M`/`BLOCK_N`) independently — some hardcoded,
some via a small heuristic, some autotuned. Grep `BLOCK_M`/`BLOCK_N` /`BLOCK =`
in the target file to find the actual source before changing it.

XPU-specific changes to these kernels are usually NOT edited in the vLLM source.
The Triton repo applies them as a patch on a pinned vLLM commit
(`benchmarks/.../vllm/<kernel>/<kernel>.patch`). Edit the `.patch`, not a copy.

### Tile-size autotuning pattern

The codebase standardizes on **native `@triton.autotune`** for tuning tile
sizes — not hand-written Python `select_block()` heuristics. The general shape:

```python
CONFIGS = [triton.Config({"BLOCK_M": bm}, num_stages=2) for bm in (16, 32, 64)]
# Pin num_stages explicitly — the default (3) can cost a few % throughput.

@triton.autotune(
    configs=CONFIGS,
    key=["BLOCK_SIZE", "HEAD_SIZE", "IS_3D", "num_queries_per_kv"],
    prune_configs_by={"early_config_prune": prune_fn},  # drop invalid configs
)
@triton.heuristics(   # derive dependent constexprs from the tuned value
    {"BLOCK_Q": lambda args: args["BLOCK_M"] // args["num_queries_per_kv"]}
)
@triton.jit
def kernel(...): ...
```

Conventions worth reusing:
- Derive dependent params (e.g. `BLOCK_Q`) via `@triton.heuristics` so they drop
  out of the explicit kernel args and launch call.
- Enforce constraints (e.g. "derived value must be power of 2") in the prune
  function at autotune time, not in Python before launch.
- When a launch dimension depends on a tuned param, make `grid` a
  `lambda meta: ...` so it reads the selected config.
- Add a parallel `@triton.autotune` with a single no-op config to a companion
  kernel as a "placeholder framework" for future tuning.

Do NOT replace existing kernel autotuning with a deterministic Python heuristic
— that is the old hardcoded approach autotuning is meant to replace. Autotuning
can pick different tile sizes per workload signature than a fixed rule would.

### Benchmark a kernel after a tile-size change

```bash
# In intel-xpu-backend-for-triton, after applying the vLLM patch:
python benchmarks/triton_kernels_benchmark/vllm/<kernel>/<kernel>_benchmark.py
# Common env knobs: DEBUG_BENCH=1 runs one config; FP8=1 selects the fp8 set.
```
Validate on the actual target GPU (BMG/PVC) and compare against `main` — "no
regression" is the bar for a tuning change that should match existing heuristics.

## Anti-patterns

- Testing only on CUDA and assuming XPU works — attention backends differ
- Using `torch.cuda.*` APIs in XPU codepaths — use `torch.xpu.*` equivalents
- Forgetting `--enforce-eager` when debugging — CUDA graphs hide failures
- Running without oneAPI sourced — SYCL device init silently fails
- Editing `triton_unified_attention.py` directly for XPU changes — edit the
  `unified_attention.patch` in the Triton repo instead
- Replacing kernel autotuning with a Python-side heuristic — the codebase
  standardizes on `@triton.autotune` + `@triton.heuristics` + config pruning
