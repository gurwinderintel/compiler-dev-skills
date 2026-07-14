# Perf levers & correctness traps (detail)

Companion to `../SKILL.md`. Read when you need the full lever/trap detail.

## Perf lever catalog (when to use)

- **2D-block / tensor-descriptor IO** (Xe2/Xe3 — highest impact): replace
  pointer/scalar `tl.load/store` with `tl.make_tensor_descriptor` / HW block
  load. Gate behind a `tl.constexpr` so the non-TD branch is dead-code
  eliminated; auto-enable per platform. `block_shape` must be **pow2 per axis**
  → for non-pow2 head_size / GQA, **pad-to-next-pow2 + in-kernel mask** on the
  *load* (zero-fill is safe); keep the *store* pow2-only (padded write corrupts
  neighbors). Do pow2/stride gating in the Python wrapper. (~1.9x TD Q-load.)
- **Tile size, not block size**: decouple compute `TILE_SIZE` (e.g. 16) from KV
  paging `BLOCK_SIZE` (64) via `%BLOCK_SIZE` offset + block-table remap,
  `static_assert(BLOCK_SIZE % TILE_SIZE == 0)`. Widen CUDA-tuned tiles
  (`BLOCK_M` 16→32) to saturate the matrix engine on matmul-bound prefill; gate
  on pow2 GQA, no-op decode/non-pow2. (~1.7–2x microbench, ~1.5x E2E.) A
  too-large tile tanks the TD path.
- **@triton.autotune** BLOCK_M/N, `num_warps`, `num_stages`, XPU `grf_mode='256'`.
  Derived constexprs via `@triton.heuristics`, grid as meta-lambda,
  `early_config_prune` drops invariant-violating (non-pow2) configs. Strip
  fixed-shape `tl.multiple_of`/`boundary_check` hints. Encode the kernel's real
  invariant, not an empirical crash blocklist.
- **SLM-stage large FMA dots** on non-DPAS iGPUs: tile K at `ttg.convert_layout`
  via `ttg.local_alloc`/`local_load`, NOT by rewriting `tt.load` (re-issues
  traffic, kills coalescing). Gate on `BlockedEncoding` → auto-no-op on DPAS.
  (geomean ~1.86x + unblocks compiles that overflowed 256KB PTSS scratch.)
- **Real vectorization**: `memory::aligned_vector` (not `at::detail::Array`) for
  d32x4 loads / d128 stores; pack 8 bf16 into `uint4` to avoid 4× L3 write
  amplification (1.68x). Verify emitted assembly + IGC GRF mode.
- **Full occupancy**: flat 1D launch at `syclDeviceMaxWorkGroupSize` (1024), not
  a generic 256; vec_size by occupancy heuristic. (~2.25x embedding-bag.)
- **SLM atomics** for contention-bound reductions (index_add/scatter-add):
  hashed-slot + `atomicCAS` claim, flush once/workgroup, global-atomic fallback
  on collision; work-group-scoped `atomic_ref`, CAS-loop soft-RMW for 8/16-bit.
- **Dequant-avoid**: keep dequant in registers (int4 GEMV); route weight-only
  quant to native oneDNN int4 GEMM / the WNA16 oracle, not dequant+matmul (also
  fixes MoE bf16-dequant OOM); collapse FP8→FP16 table-lookup into a rebias +
  one `fmul` (-35% prefill). Audit BOTH platform early-returns AND
  platform-agnostic capability checks (a passing `check_*_supports_layer` can
  still route XPU into a CUDA-only kernel).
- **Bounded scratch** for OOM: chunked two-pass count-then-scatter → O(1)
  scratch, O(N) fast path below a size threshold.
- **Runtime-value fast-path unlock**: when a HW gate needs a compile-time
  property, add a symbolic channel to the stride/divisibility analysis, or
  loop-version under `x%d==0` rewriting to `(x/d)*d`.

## Correctness trap checklist

- **`is_cuda` applied to all platforms (the #1 XPU bug)**: SM89/SM80 checks,
  `num_warps=1` shared-mem tricks, bf16 `tl.atomic_add`, `==cuda` gates — scope
  with `current_platform.is_cuda()` / add an explicit XPU branch.
- **Hardcoded `"cuda"` string** → `torch.accelerator.current_accelerator().type`.
- **Warp size is 16 on Intel GEMM Triton, not 32** — source `threads_per_warp`
  from compiled-kernel metadata; map `gpu_subslice_count ↔ multi_processor_count`.
- **Non-square / asymmetric shapes**: always test H≠W for 2D spatial kernels
  (a width-index-uses-height bug is invisible when H==W).
- **Sentinel indices in random test data**: exclude NULL_BLOCK_ID (0) from
  `randperm` draws — the kernel skips it and `allclose` reads uninitialized
  `new_empty`.
- **Unsigned index wraparound**: OOB index → huge value → device assert; add a
  host bounds check (`at::aminmax` + `TORCH_CHECK_INDEX`), not device assert.
- **FP8 scale dtype** (e8m0 weight vs f32 act) silently disables oneDNN block
  quant → NaN; normalize at weight load.
- **Dtype allowlist ≠ support**: oneDNN GPU LSTM is f32/f16 only (bf16 fails).
- **Divisibility ≠ in-bounds**: may cheapen the bounds predicate, never delete it.
- **Wrong predicate var** (`scale!=0` always true — gate on zero-point instead):
  silent, passes accuracy tests.
- **Per-dtype test memory guards**: a fixed `largeTensorTest("NGB")` can't tell
  float32 (~26GB) from float16 (~18GB) — pass a callable `size(self, *args)`.

## Verify depth
For memory-bound kernels compare against the **bandwidth ceiling (BW%)**, not
TFLOPS; `unitrace -g ComputeBasic` for L3/latency counters. Validate on **both
PVC and BMG** (tile choices diverge). Compiler passes: assert the intended
instruction is actually emitted (parse LLIR) — output-only tests pass when a
pass silently no-ops. Run XPU ops one-per-process where feasible (cumulative
first-call JIT across a long matrix can blow a timeout and look like a hang).
