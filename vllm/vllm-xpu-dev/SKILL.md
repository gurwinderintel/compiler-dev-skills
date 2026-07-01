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

## Which vLLM repo does a fix belong in?

There are three vLLM-related codebases — putting a fix in the wrong one means
it never reaches users (or never reaches the benchmark):

- **`vllm-project/vllm`** — true upstream. The Triton benchmark suite pins and
  patches *this* (`unified_attention.patch` etc.).
- **Intel vLLM fork** (`intel-innersource/applications.ai.gpu.vllm-xpu`) — where
  XPU-specific fixes land and you have push access (analogous to the internal
  PyTorch repo). A fix here does **NOT** flow into the Triton benchmark, because
  the benchmark pins upstream, not the fork.
- **Triton repo `*.patch`** — carries changes the pinned upstream lacks, *for the
  benchmark only*.

Decide by what the change *is*, not where you first edited it:
- A change to **kernel/general code** (e.g. the TD `use_td_qo` / `_is_pow2_nq`
  gate, which is upstream vLLM code) belongs in **vLLM** — primary PR to the
  Intel fork. Verify it's not patch-introduced: with the benchmark's vllm clone
  clean (no patch), `grep` the symbol — if it's already there, it's vLLM code.
- A change only to **tile sizing / BLOCK_M / config** that the benchmark needs
  can live in the Triton `.patch`.
- If the real fix goes to the **fork**, the Triton `.patch` is still needed as a
  standing carry so the benchmark reflects it — it is NOT auto-superseded by the
  fork PR (different repo than the pin). Say this explicitly in the patch PR.

## Contributing to vllm-project/vllm

vLLM uses `ruff`, `mypy`, `isort`. Before pushing:
```bash
pip install -e ".[lint]"
ruff check vllm/worker/xpu_*.py
mypy vllm/worker/xpu_worker.py
```

PR checklist: describe the XPU-specific change, include benchmark numbers
if perf-related, tag `@vllm-bot run xpu tests` in a comment to trigger XPU CI.

### Upstream PR mechanics (vllm-project/vllm)

- **DCO is required** — every commit needs a `Signed-off-by:` trailer or the DCO
  check hard-fails and blocks merge. Commit with `git commit --signoff` (amend
  existing ones: `git commit --amend --no-edit --signoff`, then force-push).
- **`buildkite/intel-ci` is the XPU CI** — but for outside-fork PRs it fails
  in ~2s with an "Access"/permission signal until a maintainer authorizes it.
  A sub-5s "fail" is a gate, not a test failure; a real build takes minutes.
- **`pre-run-check`** fails until a maintainer adds the `ready`/`verified` label
  (or the author has ≥4 merged PRs) — same outside-contributor gate as the
  internal repos; you can't self-clear it.
- **Rebase before pushing an external fork PR** — a branch behind `main` makes
  the CI dispatcher refuse ("needs rebasing"); rebasing proactively avoids it.
- Verify perf changes on your own hardware and say so in the PR; upstream CI is
  CUDA and cannot validate an XPU perf claim.

### Verifying on public `main` without a full reinstall

To test a change against current public `main` when your built env is pinned to
an older commit: clone `main` and put the **whole package** on `PYTHONPATH`
(overlay), not just the one edited file. Overlaying a single file mixes new code
with the old package and breaks on drift (e.g. `KVQuantMode.NEW_ENUM` missing).
First check how far `main` has drifted (`git rev-list --count <pin>..origin/main`
and diff the target file) — if the target region is byte-identical, the pinned
build already represents it.

### Pitfall: editable vLLM install + cwd-dependent imports

With multiple editable vLLM checkouts installed, `import vllm` can resolve to a
**different repo depending on the current working directory** — so you can edit
one tree but measure/test another. Always print `module.__file__` at the top of
any verify/bench script and confirm it's the tree you changed. Pin it with
`PYTHONPATH=<repo>` rather than trusting cwd.

### Pitfall: vLLM reqs clobber triton-xpu

`pip install -r vllm/requirements/xpu.txt` (or `pip install vllm`) pulls vanilla
`triton`, overwriting the Intel `triton-xpu` build and breaking the Intel
backend (`ImportError: cannot import name 'intel' from triton._C.libtriton`).
Install vLLM with `--no-deps` (deps already present), and after any vLLM install
verify `from triton._C.libtriton import intel` still imports. Restore by
reinstalling/​copying the `triton-xpu` package if clobbered.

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

### Tensor-descriptor (TD) loads with non-power-of-2 dims

Triton's `make_tensor_descriptor` requires **every `block_shape` dim to be a
power of 2** (the middle dim of a 3D descriptor too — verified). So a TD load/
store over `num_queries_per_kv` heads is gated off when the GQA ratio isn't pow2
(e.g. Qwen2-7B 28/4=7), forcing the slow pointer path. Pattern to enable it:
- **Load** can pad: read `NQ_PADDED = next_pow2(nq)` columns (the descriptor
  zero-pads past the real extent, like `HEAD_SIZE_PADDED`), pack
  `BLOCK_M = BLOCK_Q * NQ_PADDED`, and **mask** the padding head slots
  (`head_in_group < nq`) so they don't alias the next group. Triton rejects a
  static slice `x[:, :nq, :]` — use masking, not slicing.
- **Store** cannot pad (a padded TD store corrupts neighbouring heads) — gate it
  to pow2 nq only and fall back to the masked pointer store otherwise.
- Anything deriving `BLOCK_Q` from `BLOCK_M // nq` (e.g. loop-bound helpers) must
  switch to `BLOCK_Q - 1` style math, since `(BLOCK_M-1)//nq` overshoots once
  BLOCK_M is padded. Confirm the change is a **no-op for pow2** (NQ_PADDED == nq)
  — both arithmetically and by diffing kernel output against baseline.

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
