---
name: vllm-kernel-perf
description: >-
  Tune and benchmark vLLM's Triton attention kernels. Use when: changing tile
  sizes (BLOCK_M/BLOCK_N) in vllm/v1/attention/ops/*; adding or modifying
  @triton.autotune configs; enabling tensor-descriptor loads for non-power-of-2
  GQA ratios; or benchmarking a kernel change against main. Bench methodology
  and prove-which-code-ran → [[triton-xpu-windows-build-and-bench]].
---

# vLLM Triton Kernel Performance

## Where tile sizes live

vLLM's Triton attention kernels are in `vllm/v1/attention/ops/`
(`triton_unified_attention.py`, `triton_prefill_attention.py`,
`triton_decode_attention.py`, `prefix_prefill.py`, `xpu_mla_sparse.py`). Each
sets `BLOCK_M`/`BLOCK_N` independently — some hardcoded, some via a small
heuristic, some autotuned. **Grep `BLOCK_M`/`BLOCK_N`/`BLOCK =` in the target
file** to find the actual source before changing it.

XPU-specific changes to these are usually NOT edited in vLLM source — the Triton
repo applies them as a patch on a pinned vLLM commit
(`benchmarks/.../vllm/<kernel>/<kernel>.patch`). Edit the `.patch`, not a copy.
(Repo-routing decision → [[vllm-dev]].)

## Autotuning: the standard pattern

The codebase standardizes on **native `@triton.autotune`** — not hand-written
Python `select_block()` heuristics. Do NOT replace existing kernel autotuning
with a deterministic Python heuristic; that's the old hardcoded approach
autotuning replaces. Full template + conventions →
`references/autotune-pattern.md`.

Shape of it: `@triton.autotune(configs, key=[...], prune_configs_by=...)` +
`@triton.heuristics({...})` to derive dependent constexprs (e.g. `BLOCK_Q`) +
`@triton.jit`. Pin `num_stages` explicitly — the default (3) can cost a few %.

## Tensor-descriptor loads with non-power-of-2 dims

`make_tensor_descriptor` requires **every `block_shape` dim to be a power of 2**
(the middle dim of a 3D descriptor too). So a TD load/store over
`num_queries_per_kv` heads is gated off when the GQA ratio isn't pow2 (e.g.
Qwen2-7B 28/4=7), forcing the slow pointer path. The pad-and-mask pattern to
enable it (load can pad, store cannot) → `references/tensor-descriptor-nonpow2.md`.

## Benchmark a kernel change

```bash
# In intel-xpu-backend-for-triton, after applying the vLLM patch:
python benchmarks/triton_kernels_benchmark/vllm/<kernel>/<kernel>_benchmark.py
# Knobs: DEBUG_BENCH=1 runs one config; FP8=1 selects the fp8 set.
```

Validate on the actual target GPU (BMG/PVC), compare against `main` — "no
regression" is the bar for a tuning change meant to match existing heuristics.
For sweep methodology, run-to-run variance, and proving WHICH code ran, use the
canonical benchmark reference → [[triton-xpu-windows-build-and-bench]]
(`references/benchmark-methodology.md`).

## Anti-patterns

- Replacing kernel autotuning with a Python-side heuristic.
- Editing `triton_unified_attention.py` directly for XPU changes — edit the
  `unified_attention.patch` in the Triton repo.
- A padded TD **store** — corrupts neighbouring heads; gate store to pow2 nq.
- Quoting a single-shot GPU timing — see the bench methodology reference.
