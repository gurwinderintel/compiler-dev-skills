---
name: intel-xpu-perf-and-fix-playbook
description: >-
  Optimize and fix PyTorch/vLLM/Triton kernels and codegen on Intel XPU
  (PVC/BMG/Arc). Use when fixing a correctness/perf bug in an XPU op or
  attention/MoE/quant path, deciding which repo/layer a fix belongs in,
  picking a perf lever (tile size, 2D-block IO, autotune), or building
  PyTorch-from-source to verify a torch-xpu-ops kernel change.
---

# Intel XPU Perf & Fix Playbook

How the ecosystem actually lands XPU perf and correctness work across
`torch-xpu-ops`, `pytorch`, `vllm`, and `intel-xpu-backend-for-triton`.

## Golden rules
- **Reproduce on current `main` FIRST.** ~40% of confident XPU bug reports are
  already fixed — often at a *different layer* than the report names (selector
  still checks `is_rocm` but routing moved to an oracle; "attention" bug is
  really a GEMM NaN). Trace/reproduce before writing or claiming a fix.
- **Symptom layer ≠ fix layer** (device assert → host template; kernel
  early-return → test data; opaque error → exception classifier; FMA scratch
  overflow → `ttg.convert_layout` boundary).
- Search open+closed PRs/issues before implementing. **No AI attribution** on
  any commit/PR/comment.

## Where to fix (symptom → layer)

| Symptom | Repo / layer |
|---|---|
| ATen op kernel math / atomics / tiling / vectorization | `torch-xpu-ops` `src/ATen/native/xpu/sycl/*` (kernel, or the host `*_template` above it) |
| Host-side input validation / bounds | torch-xpu-ops host template + `at::aminmax`/`TORCH_CHECK_INDEX` — NOT device `SYCL_KERNEL_ASSERT` (uncatchable in debug, vanishes under NDEBUG → silent wrong result) |
| New ATen op enablement | torch-xpu-ops new SYCL kernel + `yaml/native/native_functions.yaml` |
| Inductor bad codegen / warp=32 / reduction heuristic / atomic fallback | `pytorch` `torch/_inductor/runtime/triton_heuristics.py`, `ir.py`, `utils.py` |
| cpp-wrapper / AOTI SYCL launcher constant | `pytorch` `torch/csrc/inductor/aoti_runtime/sycl_runtime_wrappers.h` |
| dynamo / autocast / accelerator string | `pytorch` `torch/_dynamo/output_graph.py` |
| oneDNN quant conv / LSTM dtype gate | `pytorch` `aten/src/ATen/native/mkldnn/xpu/*` (+ generic `RNN.cpp`) |
| Backend/model routing, dtype-capability gate | `vLLM` `platforms/xpu.py`, `v1/attention/backends/*`, quant `get_quant_method` / MoE scheme selector |
| Quantized/MoE OOM or CUDA-kernel misroute | `vLLM` `model_executor/layers/quantization/**` + the `fused_moe/oracle/*` (routing often supersedes the selector) |
| CUDA-only custom op needed on XPU | `vLLM` reimplement as Triton, branch `current_platform.is_xpu()` |
| Attention tile / TD / perf on XPU | `vLLM` `v1/attention/ops/triton_unified_attention.py` (+ `triton_attention_helpers.py`); host launch-param override in the wrapper, kernel in `_load_q_td` etc. |
| Native fused GEMM/MoE behind the Python op | out-of-tree `vllm_xpu_kernels` (coordinate a version bump) |
| Triton 2D-block lowering / stride / divisibility analysis | `intel-xpu-backend-for-triton` `third_party/intel/lib/*` (new TTGIR pass at `ttg.convert_layout`; `TritonIntelGPUToLLVM/`, `TritonGENToLLVM/`); wire via `Passes.td` + `triton_xpu.cc` + `compiler.py` |
| Triton vLLM-kernel autotune / tile tuning | benchmark `.patch` overlay, NOT compiler source |
| Exception class defeats autotuner recovery | classify at the C/C++ build-log site, raise `OutOfResources` (not opaque error) |

## Perf levers, ranked by measured gain (deep detail: references/perf-pr-deep-analysis.md)

Gains below are measured from merged PRs (hardware in parens); pick by bottleneck.

- **Get onto 2D-block IO** where the compiler fell back to scalar gather (matmul-underutilized / transposed / grouped GEMM): fix stride analysis for runtime/column-major strides, cost-guard layout remat, `tl.make_tensor_descriptor`. **2.8–7.7x** (grouped GEMM), ~3x transposed. `block_shape` pow2/axis → pad-to-pow2 + mask on *load*, store pow2-only.
- **Split-K two-stage reduction** for M≫N low-occupancy column reductions (norm bwd γ/β): **~40x** (PVC 9→0.21ms). Gate on M>64K, occupancy<50%.
- **Register-dequant FP8→bf16/fp16** via bit-reinterpret + single `fmul` rebias (kill LUT+select): **−59% / −35%** on fp8-KV attention (PVC/BMG). i16 mask domain only (PVC IGC FTZ bug); bypassed on Xe3P+.
- **Vectorize contiguous-axis IO** with `memory::aligned_vector` / pack 8 bf16→`uint4` (memory-bound, high L3-write / scoreboard stalls): **1.4–4x** (BMG/PVC). Gotcha: needs alignment+divisibility, else silent scalar fallback — shape-specific, can regress untested shapes.
- **Tile size ≠ block size**: decouple `TILE_SIZE` from KV `BLOCK_SIZE`; widen CUDA-tuned `BLOCK_M` 16→32 for matmul-bound prefill. **~1.5–2x**. Gate pow2 GQA, no-op decode.
- **@triton.autotune** + `@triton.heuristics` + `early_config_prune`; loop-fission multi-dot loops to cut live accumulators (grf_mode 256, **+10–27%**).
- **Host-overhead** (eager/launch-bound only — vanishes under CUDA graphs): C-ext stream/device lookup (**1.37x**), native op vs einops (**8–21x/op, +22% E2E**), deferred event sync.
- **Fuse to drop HBM roundtrips** (act+quant, RoPE+KV-write): small (+1–6%), workload-dependent.
- **Dequant-avoid routing** (WNA16 oracle over bf16 dequant): fixes MoE OOM. **SLM atomics** for scatter: data-dependent — verify locality (regressed broad workloads in #2294). **Bounded scratch** (two-pass count-then-scatter) for OOM.

## Correctness traps (top ones — full list in references/levers-and-traps.md)

- **`is_cuda` / `"cuda"` applied to all platforms** (the #1 XPU bug): SM checks, `num_warps=1` tricks, bf16 atomics — scope with `is_cuda()` / add an XPU branch; use `torch.accelerator.current_accelerator().type`.
- **Warp size is 16 on Intel GEMM Triton, not 32.**
- **Test non-square shapes** (H≠W), **exclude sentinel indices** (NULL_BLOCK_ID 0) from random draws, and use a **callable per-dtype memory guard**.
- **Host bounds check, not device `SYCL_KERNEL_ASSERT`** (uncatchable in debug, silent-wrong under NDEBUG).
- **FP8 scale dtype** / **dtype allowlist ≠ support** / **wrong predicate var** — all silent, pass accuracy tests.

## Build & verify

- **torch-xpu-ops has NO standalone build** — it compiles vendored inside
  PyTorch. Build PyTorch from source:
  ```
  git submodule update --init --recursive   # nested: fbgemm/asmjit, tensorpipe/libuv
  USE_XPU=1 USE_CUDA=0 BUILD_TEST=0 MAX_JOBS=64 python setup.py develop
  ```
  Version-match via pytorch `third_party/xpu.txt` (pins the torch-xpu-ops commit
  for a release tag); prefer a **release tag** — `main` tracks pytorch main HEAD.
  Place the modified torch-xpu-ops at `third_party/torch-xpu-ops` checked out to
  the pin with edits UNCOMMITTED (the build's `git checkout <pin>` preserves
  them). `cc1plus killed` on a CI runner is a build OOM (-j40), not your change;
  a ≥256GB box handles MAX_JOBS=64.
- **vLLM**: editable install; runtime kernels from `vllm_xpu_kernels`. **XPU
  defaults to FlashAttention, not the Triton unified attn kernel** — force
  `attention_backend="TRITON_ATTN"` to exercise Triton perf work E2E.
- **Verify as bug-vs-fix contrast on hardware**: run the failing case on the
  stock build AND the fixed build; show the numeric/behavioral delta. For
  memory-bound kernels compare against the **bandwidth ceiling (BW%)**, not
  TFLOPS; `unitrace -g ComputeBasic` for L3/latency counters. Validate on **both
  PVC and BMG** (tile choices diverge). Confirm the fixed path is actually
  exercised. Run XPU ops one-per-process where feasible (cumulative first-call
  JIT across a long matrix can blow a timeout and look like a hang).

## PR mechanics & gates
- vLLM: `git commit --signoff` (DCO required); needs a `ready`/`verified` label
  or ≥4 merged PRs before full CI runs. torch-xpu-ops: no DCO; outside
  contributors need a maintainer "approve and run" — otherwise only the
  non-functional `auto-label` job runs (ignore it as a signal).
- Report a before/after numeric contrast in the PR body; state hardware and
  build (from-source, tag/commit).

## References (progressive disclosure)
- `references/levers-and-traps.md` — full perf-lever & correctness-trap detail.
- `references/perf-pr-deep-analysis.md` — 31 merged perf PRs, measured gains, bottleneck→lever matrix, anti-patterns.
- `references/untapped-techniques-study.md` — forward-looking study of NOT-yet-applied techniques (git-mined + research); Xe-vs-NVIDIA applicability; B60 experiment backlog.
- `references/measured-experiments-b60.md` — hardware-measured results; why the three "cheap flag" backlog items weren't cheap (read the kernel body, not the config diff).

Related: [[upstream-pr-lifecycle]], [[ci-driven-iteration]], and the repo-specific
`vllm-xpu-dev`, `pytorch-xpu-dev`, `compiler-pass-dev` skills.
