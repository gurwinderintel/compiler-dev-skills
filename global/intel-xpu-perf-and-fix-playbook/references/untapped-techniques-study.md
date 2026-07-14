# Intel XPU: Untapped Performance Techniques — A Study

*Forward-looking. Scope: techniques the operator has NOT yet applied on Intel Xe2 (Battlemage/BMG, B-series incl. B60) / Xe3 (Panther Lake), sourced from git-history mining and research literature. Evidence for every finding is flagged **[measured]** / **[claimed]** / **[theoretical]**. NVIDIA-origin ideas are explicitly stress-tested for Xe applicability (DPAS ≠ tensor-core; LSC 2D-block ≠ TMA; XMX A/B operands are 8- or 16-bit only).*

---

## 0. The load-bearing hardware constraints (read first)

Three facts govern which literature tricks map to Xe, and they recur throughout this study:

1. **XMX A/B matrix operands are only 8-bit or 16-bit** (`sycl_ext_intel_matrix.asciidoc`). There is **no native INT4/INT2/FP4 matrix op**. Every low-bit scheme is therefore *forced* to upconvert-in-register to INT8 (weight-only-int) or BF16/FP16 (FP-based) before the systolic multiply. This reframes "dequant-in-register" from an optimization to a **hard requirement** — and it kills any direct port of NVIDIA W4A4 int4-tensor-core paths. **[measured/spec]**
2. **LSC 2D-block ≠ TMA.** Xe has no async TMA descriptor engine or `cp.async`-with-eviction-hint. The Xe analog is the 2D-block message + software `num_stages` prefetch to L1 + the hardware scoreboard for L1→GRF. FA-3 / Marlin / DeepGEMM tricks that lean on TMA or `cp.async` are *ports-in-spirit*, not lift-and-shift.
3. **GRF is a hard occupancy knob, not free.** Xe2 offers 128 vs 256 regs/thread (16 KB doubleGRF); 256-GRF caps the WG at ~32 threads vs 64. IGC's register allocator can silently regress a maxed-256-GRF kernel into spills (see §1.11). Large GRF is mandatory for large-tile GEMM/attention but must be verified in IGC asm, not assumed.

---

## 1. Top opportunities (ranked by impact × applicability-now × evidence strength)

### 1.1 Persistent kernels for GEMM and attention
- **Source:** Triton persistent-matmul tutorial (`09-persistent-matmul.html`). **[claimed for CUDA; theoretical for XPU]**
- **Mechanism:** Cap the grid at the Xe-core count, stride one program over many output tiles, amortizing launch overhead and eliminating the trailing-tile (wave-quantization) tail.
- **Why Xe2/Xe3 specifically:** The basic persistent loop uses plain `tl.load`/`tl.store` — **no TMA dependency**, so it is directly portable to Xe. Xe2/Xe3 have modest Xe-core counts (esp. BMG/B60), so the trailing-tile tail is a proportionally larger fraction of runtime than on a 132-SM H100.
- **First target:** `03-matrix-multiplication.py` tutorial kernel and the flash `attention` benchmark kernel (which today only reorders the grid via a `TWISTED_GRID` flag — a reorder, *not* a persistent loop).
- **Risk/gotcha:** Persistent scheduling raises live-register footprint (loop-carried tile index + accumulators held longer) → verify no GRF spill on 256-GRF configs. Tail-elimination win shrinks when M·N already produces ≫ Xe-core tiles.

### 1.2 Stream-K GEMM (iteration-balanced K partitioning + workspace fixup)
- **Source:** Stream-K, arXiv:2301.03598. Hardware-validated for Xe via **CUTLASS-SYCL / sycl-tla "Stream-K GEMM ops in Python API (#800)"**. **[measured on NVIDIA; Xe feasibility proven by sycl-tla, perf unmeasured in Triton-XPU]**
- **Mechanism:** Partition aggregate MAC-loop iterations evenly across a fixed set of processing elements regardless of output-tile quantization; atomic/workspace fixup reduction stitches partial tiles.
- **Why Xe specifically:** Needs only atomic-add + workspace — **no TMA**. The Triton-XPU matmul tutorial implements *neither* split-K nor stream-K (only grouped-order L2 tiling + `num_stages`), so the entire wave-quantization tail on odd geometries is currently unaddressed. sycl-tla already proves the scheme lands on Xe.
- **First target:** Triton-XPU `03-matrix-multiplication.py`; then tall-skinny LLM projection shapes (M=10000,N=64,K=64 fp16 — the exact shape PyTorch PR #177647 tuned `BLOCK_N=64` for).
- **Risk/gotcha:** Xe `atomic_add` throughput and DPAS occupancy differ from NVIDIA; the fixup reduction can cost more than it saves on already-saturated large GEMMs. Measure per-geometry.

### 1.3 Force 2D-block I/O for non-DPAS / blocked layouts (dense non-matmul kernels)
- **Source:** deepwiki intel-xpu-backend-for-triton 5.1.2; `isBlockIOCandidate`. **[claimed: docs state "2D block IO significantly faster than scatter/gather for dense access"]**
- **Mechanism:** `isBlockIOCandidate` only enables the hardware 2D-block load when the tensor carries a **DPAS/DotDPAS** layout. Blocked layouts silently fall back to per-element scatter/gather unless `TRITON_INTEL_ENABLE_BLOCK_IO_ALL_LAYOUTS=1`.
- **Why Xe specifically:** Norms, elementwise, reductions, and KV-cache copies are pure Xe bandwidth kernels that today lose LSC coalescing. This is a **flag flip / annotation**, extremely low effort.
- **First target:** `triton_reshape_and_cache_flash.py`, RMSNorm/softmax XPU kernels, `merge_attn_states`.
- **Risk/gotcha:** The flag is global; some blocked layouts may not legalize to a valid 2D-block tile (see the `W < threadsPerWarp` bail-out, PR #6747) → guard per-kernel and check for legalization crashes.

### 1.4 QServe/QoQ W4A8: 4b→8b register upconvert → **INT8 XMX** GEMM
- **Source:** QServe, arXiv:2405.04532; mit-han-lab/omniserve. **[measured on NVIDIA: existing INT4 paths carry 20–90% dequant overhead, fixed by progressive dequant]**
- **Mechanism:** Progressive (two-level) dequantization with register-level parallelism keeps the GEMM at INT8 tensor-core precision; 4-bit weights unpack to 8-bit off the scalar path.
- **Why Xe specifically:** This maps **excellently** because PVC/Xe XMX natively supports INT8 but *not* INT4 (§0.1). W4A8 with 4b→8b register upconvert then INT8 XMX GEMM is exactly the hardware-aligned pattern — and vLLM's own matrix shows even W8A8 INT8 is currently unsupported on Intel GPU, so this is greenfield.
- **First target:** A Triton-XPU or SYCL W4A8 linear for LLM projections/MoE experts.
- **Risk/gotcha:** Triton-XPU issue #4327 shows a *naive* fused dequant-matmul runs **~2× slower** (0.0325 ms vs 0.0149 ms split) "due to strict matmul patterns to handle K loop" — so the win depends on getting dequant off the K-loop critical path (see §1.9 Marlin offline reshuffle), not merely fusing.

### 1.5 Extend the 2D-block-prefetch software-pipeliner to the FlashAttention K/V inner loop
- **Source:** Triton-XPU `MatmulLoopPipeline.cpp` (Pipeliner). **[claimed: pass exists for dot-loops; theoretical for attention]**
- **Mechanism:** The Xe pipeliner inserts 2D-block prefetch (stage 0) while dot/loads sit in stage `numStages-1`, overlapping HBM→L1 with DPAS. But it is "ad hoc … not a generic scheduler" and only fires when a load's transitive uses "feed a dot" — with "no attention/flash-specific handling." The flash kernel relies on generic `num_stages` with "no explicit prefetch calls."
- **Why Xe specifically:** TMA-free, Xe-native, reuses the existing block_io/prefetch machinery. Streamed K/V tiles are the dominant memory traffic in attention.
- **First target:** flash `attention` benchmark kernel K/V load; teach the pass to emit `descriptor_prefetch` for the streamed tiles (analogous to `ReduceVariableLiveness` PR #3965/#6457).
- **Risk/gotcha:** GRF pressure — extra outstanding prefetch buffers compete with the accumulator; may force smaller M tile.

### 1.6 Hardware VNNI transform during 2D-block load for DPAS operand B
- **Source:** `cl_intel_subgroup_2d_block_io` extension; DPAS vISA spec. **[claimed/spec: Src1 needs packed layout, OPS_PER_CHAN=2 for BF16/FP16]**
- **Mechanism:** `vnni_transform` flag on the block load interleaves consecutive K elements into DPAS's required Src1 GRF layout **in-flight** (applied for DotOperandEncoding kWidth=2, operand B, transpose=false).
- **Why Xe specifically:** Kernels that pre-transform B with vector ALU shuffles burn XVE cycles that **co-issue-compete with XMX** (Xe-core XVE+XMX co-issue lowers clocks). Moving the repack into the load message frees the ALU.
- **First target:** Any Triton-XPU GEMM/MoE kernel whose B-operand currently uses `tl.interleave`/shuffle repack (e.g., the quantized `fused_moe_kernel_gptq_awq` nibble path).
- **Risk/gotcha:** Only valid for specific kWidth/operand/transpose combos; verify the emitted layout legalizes and actually removes the ALU shuffle rather than duplicating it.

### 1.7 Enable `TRITON_INTEL_ENABLE_CODE_SINKING=1` (CodeSinking pass)
- **Source:** PR #7250 / `CodeSinking.cpp`. **[claimed: "reliably reduces register spills"]**
- **Mechanism:** Sinks a pure op defined before a region-bearing op (`scf.for/while/if`) and unused inside it down to its first use after it, shortening live ranges; iterates to fixpoint so load→convert_layout→use chains fully sink.
- **Why Xe specifically:** Directly attacks GRF spill, the #1 Xe register-pressure failure mode (§0.3, §1.11). Opt-in flag, near-zero effort.
- **First target:** Register-heavy 256-GRF flash/GEMM kernels; measure spill bytes in IGC asm before/after.
- **Risk/gotcha:** It is opt-in for a reason — verify no correctness/scheduling regression; combine with a spill-bytes check.

### 1.8 Explicit LSC cache-control: uncached streaming stores + cached reused prefetch
- **Source:** deepwiki 5.1.2; complements merged PRs #6775 / #6978 (eviction-policy routing). **[claimed: Xe guidance says streaming accumulator stores should be L2 write-back/uncached]**
- **Mechanism:** LSC 2D messages carry cache controls L1C_L3C … L1UC_L3UC. Tag one-shot output stores uncached (don't pollute L2 with write-once data); tag reused K/V prefetch as cached (L1/L3).
- **Why Xe specifically:** *Extends* the operator's already-merged EVICT_LAST work (#6978) and eviction→LSC-mode routing (#6775) to the **store side**, which those PRs did not cover. GEMM/attention epilogues writing large M×N tiles currently leak L2 bandwidth.
- **First target:** DPAS accumulator writeback in GEMM/attention epilogues; the FP8-fused `merge_attn_states` store.
- **Risk/gotcha:** Prefetch shape is capped (2048 B, 64 B/column, 32 rows) — tile the prefetch to fit. This *extends* an already-done finding, so scope it as the store/prefetch complement, not a re-do.

### 1.9 Marlin offline weight+scale reshuffle into DPAS operand layout (W4A16)
- **Source:** MARLIN, arXiv:2408.11743; IST-DASLab/marlin. **[measured on NVIDIA: ~3.87× W4A16 to batch 16–32]**
- **Mechanism:** Reshuffle weights/scales **offline** into the exact tensor-core operand organization so packed 4-bit weights dequant *directly* into MMA register layout with no runtime SMEM shuffle; order dequant vs MMA to saturate both pipelines.
- **Why Xe specifically:** This is the fix for the §1.4 slowdown. The Xe analog is offline pre-pack into **DPAS operand layout** + 2D-block-prefetch double-buffering + VNNI-transform-on-load (§1.6). Triton-XPU's dequant path has no offline reshuffle.
- **First target:** vLLM-XPU quantized-MoE / W4A16 linear (currently generic `fused_moe_kernel_gptq_awq`, bit-shift/mask dequant inside the Triton K-loop).
- **Risk/gotcha:** Marlin's exact `ldmatrix` layout and `cp.async` are NVIDIA-specific — this is a **port-in-spirit**. The offline reshuffle target layout must be derived from the Xe DPAS Src1 packed format, not copied from Marlin.

### 1.10 Split-K for skinny MoE decode GEMMs (SPLIT_K currently hardcoded to 1)
- **Source:** PyTorch MoE blog + Stream-K contrast. **[measured on NVIDIA: ~18–20%; theoretical for XPU]**
- **Mechanism:** Partition the K reduction across threadblocks, raising parallelism from M·N to M·N·SplitK; atomic/scratchpad reduction stitches partials.
- **Why Xe specifically:** The merged XPU `fused_moe.patch` autotune generator **only emits `SPLIT_K:1`**; `matmul_ogs` already supports `split_k>1` with a scratchpad path. Batch-1 decode QKV/O projections produce too few tiles to saturate Xe-cores.
- **First target:** XPU `fused_moe` autotune space; enable and sweep `SPLIT_K ∈ {1,2,4,8}` for small-M.
- **Risk/gotcha:** Xe `atomic_add` support and DPAS occupancy differ; the extra reduction pass can lose. Measure per-shape.

### 1.11 Guard against IGC register-allocator spill regressions on 256-GRF Xe2 kernels
- **Source:** intel/llvm issue #22240. **[measured: cutlass SAGE FMHA 0→4096 B spill, +45% instructions, ~33% slowdown (13.27→17.62 ms) after IGC 2.34.4 switched HYBRID_BC_RA→GRAPH_COLORING_SPILL_FF_RA + `-GRFBumpUpNumber 2`]**
- **Mechanism (cautionary lever):** A maxed-256-GRF kernel has *no higher-GRF fallback*, so an allocator change spills. `IGC_VISAOptions` overrides did **not** help.
- **Why Xe specifically:** This is a direct Xe2 production regression on a register-heavy attention kernel — the exact class the operator's flash work touches.
- **Action:** Always inspect IGC output for nonzero spill on register-heavy XPU kernels; **pin the IGC toolchain version** in CI; prefer reducing live footprint (smaller tile / fewer simultaneous DPAS accumulators, §1.7) over assuming `grf_mode='256'` is safe.
- **Risk/gotcha:** Not a speedup by itself — a regression tripwire that gates every 256-GRF technique here.

---

## 2. Technique families — canonical literature vs. XPU repo state today

### A. Attention scheduling
- **Canonical:** FA-3 warp specialization (producer TMA / consumer WGMMA, 35%→75% H100 util) **[measured]**; FA-3 ping-pong GEMM-softmax overlap across warpgroups **[measured]**; FA-3 FP8 block-quant + Hadamard incoherent processing (~1.2 PFLOP/s, 2.6× lower error) **[measured]**.
- **XPU today:** Flash kernel has **no** distinct warp roles, no ping-pong, autotunes fp16/bf16 only. Overlap is implicit via fused inner loop + `num_stages`. FlexDecoding *does* use XMX native **M=1** vector-matrix to drop CTX_q padding + split-K **[claimed, PyTorch 2.9 blog]** — the operator should treat that as the decode reference.
- **Gap/verdict:** Warp-spec/ping-pong are **bound to Hopper TMA+async WGMMA**; the Xe-native equivalent (split subgroups/EU-threads into load vs DPAS roles via 2D-block-load + SLM staging, using named barriers for phase handoff) is a genuinely *new design*, not a port — **[theoretical]**, moderate applicability. FP8 attention is **hardware-gated** on Xe XMX FP8 maturity — speculative.

### B. GEMM tiling / scheduling
- **Canonical:** Stream-K (§1.2), persistent (§1.1), split-K (§1.10), Marlin striped-SM + in-L2 FP32→FP16 partial reduction **[measured]**.
- **XPU today:** matmul tutorial has *only* grouped-order L2 tiling + `num_stages` — **no** split-K/stream-K/persistent. PyTorch Inductor already ships XPU-specific GEMM configs (`BLOCK_N=64` tall-skinny #177647, `grf_mode='256'` fused GEMM #7236) **[claimed]**.
- **Gap/verdict:** Stream-K and persistent are the highest-value missing scheduling schemes and are TMA-free → high XPU applicability. Marlin in-L2 reduction benefit on the Xe cache hierarchy is **[theoretical]**.

### C. Dequant / low-bit
- **Canonical:** Marlin (§1.9), Machete (wide 128-bit packed loads + parallel-nibble register upconvert; transpose trick to keep dequant weights as register-sourced operand) **[claimed]**, QServe W4A8 (§1.4), OCP MX (block-32 shared scale → BF16 upconvert) **[measured accuracy]**, KIVI 2-bit asymmetric KV (per-channel key / per-token value, 2.35–3.47× throughput) **[measured]**, KVQuant pre-RoPE key quant **[measured, <0.1 ppl @ 3-bit]**.
- **XPU today:** Generic Triton nibble split + `tl.interleave` (issues #4327/#4407); **no** offline reshuffle, no wide-packed-load+parallel-nibble, no async double-buffer. vLLM matrix shows W8A8/FP8 **unsupported** on Intel GPU → all low-bit KV quant is **absent**.
- **Gap/verdict:** Everything here funnels through §0.1 (XMX 8/16-bit only) → the correct XPU pattern is *always* upconvert-to-INT8-or-BF16-in-register. Machete's transpose trick is **[plausible/ADJACENT]** — DPAS operand-residency semantics differ from wgmma and need verification. KV-quant kernels (KIVI/KVQuant) are clean greenfield XPU candidates.

### D. MoE
- **Canonical:** MegaBlocks block-sparse dropless dMoE (up to 40% vs Tutel, 2.4× vs Megatron) **[measured]**; ScatterMoE fused scatter/gather-into-GEMM **[measured]**; DeepGEMM contiguous vs masked grouped GEMM **[claimed]**; column-major tile scheduling for L2 weight reuse (L2 hit +254%, DRAM −49%, up to 4.4× on H100) **[measured]**; DeepEP FP8-dispatch all-to-all **[measured]**.
- **XPU today:** Padded/aligned dense-grouped-GEMM (`moe_align_block_size`). Merged XPU patch already moved A-load to in-kernel `a_desc.gather(...)` (the *load half* of ScatterMoE) and autotunes `GROUP_SIZE_M ∈ {1,8,16}` — but **output scatter into the 2nd-GEMM epilogue is still separate**, SPLIT_K hardcoded to 1, no true column-major schedule tested, and **no native SYCL `moe_align_block_size`** exists in torch-xpu-ops (falls back to Triton/slow path).
- **Gap/verdict:** (i) Native SYCL counting-sort+cumsum `moe_align_block_size` is a clear missing kernel **[theoretical]**. (ii) Fuse output scatter into 2nd grouped-GEMM epilogue **[ADJACENT]**. (iii) Column-major L2-reuse schedule: the *principle* is already in XPU AGENTS guidance (grid axis-0 = tile, higher axis = expert; 20%–2× loss from misordering) but the specific column-major-vs-grouped autotuned choice for small-M decode is unbenchmarked. (iv) DeepEP is **not portable** (NVSHMEM/NVLink) — only the *concepts* (FP8 dispatch to cut oneCCL all-to-all bytes, comm/compute overlap) transfer.

### E. Memory / IO
- **Canonical:** VNNI-transform-on-load (§1.6), descriptor CSE / hoist descriptor out of K-loop (build payload once, mutate set_x/set_y) **[claimed]**, LSC cache hints (§1.8), single-block d16 prefetch (PR #7269, already merged as ADJACENT), 2D-block STORE limited to v_blocks=1 (loads allow 4) → serialized accumulator writeback **[claimed]**, SLM bank-conflict odd-stride/+1 padding (32 banks × 4 B) **[measured on oneAPI sample]**, `num_stages` HBM→L1-only pipelining **[claimed]**.
- **XPU today:** Merged EVICT_LAST (#6978), eviction→LSC routing (#6775), 256b widen (#6787), runtime-stride 2D-block (#6974), transposed-pitch fix (#6909), 1D→2D reshape bail-out (#6747). **Not** done: descriptor CSE hoist, store-side cache hints, v_blocks=1 store coalescing workaround.
- **Gap/verdict:** The **2D-block STORE v_blocks=1** limit is a concrete epilogue bottleneck — candidate is to stage the accumulator through a single wide store layout / coalesce writeback tiles **[theoretical]**. Descriptor CSE hoist directly attacks address-gen instructions that serialize against XMX **[claimed, ESIMD/Xe guidance]**. SLM padding applies only to SLM-*using* kernels (paged-attn reductions, MoE gather-scatter, transposes) — **not** the GRF-resident attention path (Triton-XPU FlexAttention keeps Q/score/O in GRF, avoids SLM entirely).

### F. Occupancy / codegen
- **Canonical:** grf_mode 256 large-GRF **[claimed]** with IGC spill caution (§1.11) **[measured]**; SIMD16 vs SIMD32 (Xe2 dropped SIMD8; SIMD16 more agile on divergence, SIMD32 doubles register pressure) **[claimed]**; EU/HW-thread-occupancy-aware WG sizing (torch-xpu-ops LayerNorm #3738: use preferred wg_size only when <50% HW threads idle) **[claimed w/ profiling: barrier sync ~31.5% stalls at wg=1024/SIMD32]**; DPAS pipelining (SD=8, RC=8, size M tile to multiple of RC=8, cluster DPAS, move exp/scale/mask ALU out of the MMA loop) **[spec]**; PyTorch XPU Inductor heuristics (pointwise configs #167712, threads_per_warp=16 #163315, persistent-reduction XBLOCK #169257, FlexConfig num_stages=1 #143553, zebin format #167972, static launcher #169938) **[claimed, tuned on B580]**.
- **XPU today:** Inductor path is well-tuned by the Intel Triton team; hand-written Triton/SYCL kernels less so.
- **Gap/verdict:** **SIMD16 for divergent (causal/masked) attention** vs SIMD32 for coherent dense GEMM is an underused lever — but note `IGC_ForceOCLSIMDWidth` "did not override in the SAGE regression," so it is **not always honored** (uncertain). DPAS RC=8 M-tile alignment + ALU-out-of-MMA-loop is a clean **[theoretical]** attention win.

---

## 3. Git-discovery method notes (what pickaxe/file-history surfaced that keyword search misses)

Keyword search over the *current* tree would miss these because the signal lives in **diffs, commit messages, and renamed/deleted files**, not in a greppable current symbol:

- **`git log -S` (pickaxe) on gating predicates.** The four-gate EVICT_LAST promotion in `AnnotateCacheControl.cpp` (PR #6978 / `a696f065c`) is only legible by diffing the commit that introduced the *warp-broadcast-factor ≥2* and *per-loop byte-budget* conditions — a symbol grep finds the function but not *why each gate exists*.
- **Pass renames hide capability folding.** `WidenLoadStoreEncoding.cpp` (PR #6787 / `911b885dd`) was a *rename* of the store-widening pass to fold in load-widening ("loads stuck at 128b even though lowering handles 256b"). Grepping `WidenStore...` on HEAD finds nothing; only file-history / `--follow` surfaces the merge.
- **Reverted commits are invisible to HEAD grep.** The MoE routed-expert device-cache + async-D2H rewrite (PR #39917 / `8189a1591`) was **reverted by #42434 / `8c79ad658`** — a cautionary ADJACENT finding that only `git log --all`/PR archaeology reveals.
- **Reland chains carry the real bug story.** MaterializeBlockPointer `W < threadsPerWarp` bail-out is PR #6747, a **reland of #6693** (`2a416511b`) — the batch16 flex_attention CI crash rationale lives in the reland commit body, not the code comment.
- **Removed files = removed slow paths.** The `moe_align_block_size` CUDA rewrite (PR #19572 / `ffb2cd6b5`) **removed 450 lines** incl. the `moe_align_block_size_triton` path; only a diff shows the Triton fallback was deleted, informing the "native SYCL kernel absent on XPU" gap.
- **Autotune-space edits are single-line diffs.** `SPLIT_K:1` hardcoding in `fused_moe.patch`, `grf_mode:'256'` (#7236 / `15823d92e`), `{"split_k":1}` on SM90 (#30528 / `1f19d8f89`), and `USE_TMA=bool(torch.xpu.is_available())` (#172316 / `8f0645baa6a`) are all one-token config diffs invisible to feature-level keyword search but decisive for tuning.
- **Removed casts as correctness caveats.** The merged XPU MoE patch **removed the int64 `offs_token` cast** — a latent large-token-count correctness caveat surfaced only by diffing the patch, not by reading current code.
- **`--follow` across per-K splits.** topk's `TensorTopKSbtopkKernel_k*.cpp` per-K AOT split (#3683 / `9054dacf`) exists to parallelize AOT compile + compile-time-resolve direction — the intent is in the commit message, and the files look like unrelated duplicates to a grepper.

---

## 4. Prioritized experiment backlog (B60 / BMG)

Each: hypothesis · file to touch · how to measure. Effort/risk noted.

1. **Flip `TRITON_INTEL_ENABLE_BLOCK_IO_ALL_LAYOUTS=1` on dense bandwidth kernels.** *Hypothesis:* RMSNorm / softmax / `reshape_and_cache` gain 2D-block coalescing vs scatter/gather → measurable BW% jump. *Touch:* env flag + per-kernel guard in `isBlockIOCandidate` (or annotate `ttig.block_io`). *Measure:* achieved DRAM BW% via unitrace/onetrace L3+DRAM counters; expect closer to peak HBM. *Effort:* low. *Risk:* legalization crash on non-2D-legal tiles. **[theoretical → measure]**

2. **Enable `TRITON_INTEL_ENABLE_CODE_SINKING=1` on the 256-GRF flash kernel.** *Hypothesis:* live-range shortening drops spill bytes to 0 and recovers the §1.11-class regression. *Touch:* env flag; inspect `CodeSinking.cpp` fixpoint. *Measure:* IGC asm **spill/fill byte count** + kernel ms via unitrace. *Effort:* low. *Risk:* scheduling regression. **[claimed → measure]**

3. **Persistent-loop rewrite of `03-matrix-multiplication.py`.** *Hypothesis:* eliminating the trailing-tile tail lifts TFLOPS-vs-peak on non-tile-aligned shapes on B60's modest Xe-core count. *Touch:* tutorial matmul kernel (grid = xpu max_compute_units, stride over tiles). *Measure:* TFLOPS vs Xe2 peak across a shape sweep incl. wave-quantization-adversarial N. *Effort:* medium. *Risk:* GRF pressure from loop-carried state. **[theoretical]**

4. **Stream-K in Triton-XPU matmul, cross-checked against sycl-tla #800.** *Hypothesis:* iteration-balanced K + workspace fixup removes the odd-geometry tail with only atomic-add. *Touch:* new K-partition + reduction epilogue in matmul kernel. *Measure:* TFLOPS-vs-peak on 32k-ish and tall-skinny (M=10000,N=64,K=64) geometries; compare to sycl-tla stream-K numbers. *Effort:* high. *Risk:* Xe atomic_add throughput. **[Xe-feasibility measured via sycl-tla; Triton-XPU perf theoretical]**

5. **Enable + autotune `SPLIT_K>1` for small-M XPU MoE decode.** *Hypothesis:* raising parallelism to M·N·SplitK lifts Xe-core occupancy ~15–20% on batch-1 decode. *Touch:* XPU `fused_moe.patch` autotune config generator (currently emits only `SPLIT_K:1`); route through `matmul_ogs` scratchpad reduction. *Measure:* per-expert GEMM ms + Xe-core occupancy via unitrace; decode tokens/s end-to-end. *Effort:* medium. *Risk:* atomic reduction cost. **[NVIDIA-measured; XPU theoretical]**

6. **VNNI-transform-on-load for the quantized-MoE B operand.** *Hypothesis:* moving nibble/interleave repack into the block-load message frees XVE cycles that co-issue-compete with XMX → higher DPAS clocks. *Touch:* emit `vnni_transform` on the B-operand 2D-block load in `fused_moe_kernel_gptq_awq` lowering. *Measure:* XVE-vs-XMX active cycles + DPAS-active% via unitrace; kernel ms. *Effort:* medium. *Risk:* layout legalization; verify shuffle actually removed. **[spec → measure]**

7. **W4A8 register-upconvert → INT8 XMX linear (QServe pattern) with offline DPAS-layout reshuffle (Marlin-in-spirit).** *Hypothesis:* keeping the GEMM on INT8 XMX with off-K-loop dequant beats the fp16 baseline and avoids the issue #4327 2× slowdown. *Touch:* new Triton-XPU/SYCL W4A8 kernel + offline weight pre-pack to Xe DPAS Src1 packed layout. *Measure:* TOPS-vs-INT8-peak; compare vs naive fused-dequant (0.0325 ms) and split (0.0149 ms) baselines from #4327. *Effort:* high. *Risk:* deriving the correct Xe DPAS operand layout for the offline reshuffle. **[NVIDIA-measured; XPU theoretical]**

8. **Native SYCL `moe_align_block_size` (shared-mem counting sort + block cumsum) in torch-xpu-ops.** *Hypothesis:* a dedicated device kernel removes the Triton/slow-path fallback before every fused-MoE GEMM; also fixes the int64 `offs_token` correctness caveat. *Touch:* new kernel under `src/ATen/native/xpu/sycl` mirroring `csrc/moe/moe_align_sum_kernels.cu`. *Measure:* align-kernel ms in the MoE launch chain + end-to-end MoE tokens/s; validate int64 correctness at large token counts. *Effort:* high. *Risk:* SLM histogram bank conflicts (apply §2.E odd-stride padding). **[theoretical]**

---

### Applicability summary (rigor flags)

- **High applicability, TMA-free, strong evidence:** persistent (§1.1), stream-K (§1.2, sycl-tla-validated), block-io flag (§1.3), CodeSinking (§1.7), store-side cache hints (§1.8), split-K MoE (§1.10).
- **High-value but hardware/precision-gated:** W4A8→INT8 XMX (§1.4, needs XMX INT8 path maturity), FP8 attention (Xe FP8 DPAS unverified), MX/KV-quant kernels.
- **Port-in-spirit only (NVIDIA-specific mechanism):** Marlin `cp.async`/`ldmatrix` (§1.9), FA-3 warp-spec/ping-pong (Hopper TMA+WGMMA), DeepEP (NVSHMEM/NVLink).
- **Cautionary / uncertain levers:** IGC RA spill (§1.11, pin toolchain), SIMD16/32 (`IGC_ForceOCLSIMDWidth` not always honored), Machete transpose trick (DPAS operand residency unverified), reverted MoE device-cache (#39917).
- **Extends already-done work (scope as complement, not re-do):** §1.8 store-side + prefetch cache hints extend merged #6978/#6775 (which covered load-side eviction only).