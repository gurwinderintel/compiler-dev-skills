# Intel XPU Performance Engineering: Merged-PR Deep Analysis

*Scope: 31 unique merged perf PRs across `intel/torch-xpu-ops`, `vllm-project/vllm`, and `intel/intel-xpu-backend-for-triton` (several appeared twice in the dataset with complementary analyses; merged here). Gains flagged **[measured]**, **[author-stated, no absolute numbers]**, or **[unstated]**. Ranked within each section by evidence strength.*

---

## 1. Executive Summary — Highest-Leverage Techniques

Ranked by (measured gain × breadth of generalization × evidence strength).

### 1.1 Enable hardware 2D-block IO where the compiler fell back to scalar gather/scatter — **highest leverage**
The single largest measured wins in the corpus come from getting loads/stores onto Intel Xe's 2D-block-read/write path instead of per-element pointer gather.
- **triton #6974** (runtime row-stride 2D block load for grouped GEMM): **2.82x–7.67x [measured]** vs prior Triton (e.g. M=1024/K=N=8192: 48.92→11.18 ms = 4.37x; N=256: 7.67x), plus an additional **1.19x–1.98x** from runtime-stride prefetch.
- **triton #2347** (detect column-major from strides to keep the block pointer for transposed operands): transposed matmul **"nearly 3x" [author-stated]**; fused-attention FP16 fwd-causal improved ~22→33 TFLOPS (main) to ~33→55 TFLOPS **[measured]** across N_CTX 1024–16384.
- **triton #7147** (make RemoveLayoutConversions cost-aware so it stops cloning a 2D-block load into a scatter encoding): prevents a **~7.8% [measured]** PVC regression; the root cause was remat collapsing tile height 32→1, producing up to 4x more messages.

Why top-ranked: largest multiplicative gains, directly attributable, and the failure mode (silent fallback to gather) is pervasive across GEMM/attention/MoE.

### 1.2 Register-dequant via single-`fmul` exponent rebias (kill the FP8→BF16/FP16 LUT+select)
- **triton #7040** (FP8E4M3FN→BF16): **-59.4% latency [measured]** on fp8 KV-cache→bf16→tl.dot; 100→42 IR ops; bit-exact across all 256 byte values; no-regression on PVC+BMG.
- **triton #7029** (FP8E4M3FN→FP16): **-35% [measured]** on `kernel_unified_attention_2d` prefill_4k (96,919→62,972 µs), -21% to -35% across chunked/decode shapes; 22→11 ops/pair.

Why high: large, cleanly-isolated, bit-exact gains on the exact dequant path feeding every fp8 attention/GEMM kernel. Generalizes to any minifloat→wider-float upcast where a power-of-two multiply rebiases the exponent.

### 1.3 Wide vectorized IO along the contiguous axis (aligned_vector) to stop sub-cacheline write amplification
- **torch-xpu-ops #3496** (vectorized scatter, 16B `ld_vec`/`st_vec`): bf16 scatter **178→347 GB/s (~1.95x) [measured]** on B580, L3_WRITE 8.39M→2.10M; 224→377 GB/s (1.68x) on B60.
- **torch-xpu-ops #2012** (channels-last adaptive-avg-pool vectorized channel axis): **~4x [author-stated]** on BMG alexnet [4096,256,6,6].
- **torch-xpu-ops #1883** (channels-last maxpool vectorized): **~1.4–2x [measured]** PVC/BMG (e.g. BMG [4096,192,27,27] 9.00→5.06 ms); scoreboard stalls 831,719→497,098.
- **torch-xpu-ops #3573** (buffer-then-aligned_vector store to force IGC store coalescing in softmax slow path): **2x BW efficiency [author-stated]**; note CI flagged ~12 timm bf16 models as regressions.
- **torch-xpu-ops #1652** (group-norm bwd vectorized loads + parallel subgroup reduce): **10–40% [author-stated]**.

Why high: consistent, physically-explained (L3 write amplification / scoreboard stalls), and the pattern recurs across every channels-last norm/pool/scatter kernel. Gotcha: gated on alignment + divisibility; misaligned rows get nothing.

### 1.4 Expose parallelism in low-occupancy reductions (two-stage split-K) — largest single-kernel speedup
- **torch-xpu-ops #1880** (layernorm bwd gamma/beta split-reduction): **~40x [measured]** — PVC 9 ms→~0.21 ms; BMG 8.5 ms→~0.27 ms on tall-skinny [25088·16, 24]→[24].

Why high: enormous measured gain, textbook split-K lever for M>>N column reductions. Narrowly gated (M>64K, occupancy<50%) but transformative when it fires.

### 1.5 Beat the DMA copy engine with a persistent SM/EU-resident vectorized copy kernel below a size threshold
- **vllm #42212** (Triton copy kernel for small CPU→GPU KV swap-in): **+105–154% req/s [measured]** (H100); onload BW **4.8→37.4 GB/s**; micro-bench 8 KiB pages 40.9–48.6 vs DMA 14.9 GB/s (~2.7x).

Why high: cleanly isolated, large E2E gain, and the "copy engine is per-descriptor-overhead-bound below ~28 KiB" insight generalizes to all batched small-payload host↔device scatter/gather.

---

## 2. Lever-by-Lever Deep Dive

### 2.1 Hardware 2D-block / tensor-descriptor IO
**Mechanism.** Intel Xe2/Xe3 has 2D block load/store instructions that transfer a rectangular tile in one LSC message. The Triton backend only emits these when it can prove the memory layout is tile-eligible; otherwise it silently lowers to per-element pointer gather/scatter. Three failure modes were fixed:
- Runtime (non-constant) row stride made StrideAnalysis return "unknown" → gather. **#6974** converted `base_pitch` from a compile-time attr to a runtime operand and added symbolic-stride dataflow (`getStrideValue` through `muli(range, splat(lda))`/addptr/broadcast/trans), accepting unknown strides when AxisInfo proves 16-byte alignment.
- Transposed/column-major operands: **#2347**'s `shouldRemove()` only treated `strides[1]==1` as loadable; the fix scans all strides for the fast-changing (stride==1) dim and keeps the block pointer if it's the last or second-to-last dim, tagging `block_io="column_major"`.
- Layout remat destroying the path: **#2477... #7147** added `estimateLoadHWCost` (a 2D-block message-count proxy) and a `rematDegradesLoad` veto so RemoveLayoutConversions won't relabel a 2D-block load into a scatter encoding just to delete a `convert_layout`. Also the `USE_TD` constexpr path (**#40327**) that adds `tl.make_tensor_descriptor` load/store helpers, dead-code-eliminated when off.

**Measured gains.** #6974: 2.82–7.67x (+1.19–1.98x prefetch); #2347: ~3x transposed, attention 33→55 TFLOPS; #7147: avoids -7.8%. #40327: **[unstated]** — PR gives only a PASS/FAIL correctness matrix.
**Hardware.** PVC + BMG/B580; #40327 auto-enabled on XPU only (fails to compile on NVIDIA Triton 3.6 pipeliner, B200/H200 FAIL on TD=1).
**Generalizes to.** Grouped/batched GEMM with per-group lda, transposed dot operands (B.T, attention K), any tiled Q/K/V load, MoE experts.
**Gotcha.** Requires provable 16-byte alignment + ≥64-byte row width (#6974); FP8 column-major operands still fall back (#2347); store path still needs a constant pitch (#6974 does load+prefetch only); TD stores don't mask the padded tail so head_size=96(pad128) falls back to pointer path (#40327); message-count cost model is a proxy, not cycle-accurate (#7147).

### 2.2 Vectorization / packing along the contiguous axis (aligned_vector, wide LSC)
**Mechanism.** Reinterpret input/output pointers as `at::native::memory::aligned_vector<T, vec_size>` so each work-item processes `vec_size` contiguous elements with one vector load/store instead of N scalar accesses. For channels-last layouts the channel dim is innermost, so this coalesces per-channel scalar loads. For stores, IGC often fails to coalesce a scalar per-element write loop, so **#3496/#3573** stage results in a register array and flush via explicit `aligned_vector` stores (guarded by `can_vec_store` alignment check) to *force* store coalescing into 4xd32 / 16B messages.
**Measured/stated gains.** Scatter #3496: 178→347 GB/s (1.95x) B580, L3_WRITE 8.39M→2.10M, SEND_ALL 4.20M→2.23M; pool #2012 ~4x BMG; maxpool #1883 1.4–2x PVC/BMG w/ scoreboard stalls 831,719→497,098; softmax store #3573 2x BW-eff [author]; groupnorm bwd #1652 10–40% [author].
**Hardware.** BMG/B580/B60 (#3496, #2012), PVC+BMG (#1883), unstated (#3573, #1652).
**Generalizes to.** Any channels-last norm/pool/scatter/gather/index_select over contiguous inner slices; elementwise/reduction epilogue kernels where the compiler vectorizes loads but not stores.
**Gotcha.** Fires only when base pointers are align_bytes-aligned AND the inner dim is divisible by vec_size (else scalar fallback, zero gain). Index writes (int64 argmax in #1883) stay scalar. #3573's CI perf-bot flagged ~12 timm bf16 training models regressing 0.63–0.86x — the win is shape/dimsize-specific, **not universally positive**.

### 2.3 Register-dequant (dequant-avoidance): fmul rebias vs LUT+select
**Mechanism.** Replace the subnormal-detect + 8-entry i32 lookup table + select chain with a branchless bit-reinterpret: shift/mask the fp8 magnitude into the target format's mantissa bits so it reads as a tiny denormal, then a single `fmul` by a power-of-two constant rebiases the exponent and rescales normal *and* subnormal encodings uniformly. Signs OR'd back.
**Measured gains.** #7040 FP8→BF16: -59.4% (fp8 KV→bf16→dot), -50%/element isolated, 100→42 ops, bit-exact; #7029 FP8→FP16: -35% prefill_4k, 22→11 ops.
**Hardware.** PVC primary; BMG no-regression confirmed.
**Generalizes to.** FP8E5M2, FP4/MXFP, FP6 dequant to bf16/fp16 feeding tl.dot on backends lacking a HW f8-conversion builtin.
**Gotcha.** #7040 must stay in the i16 mask domain (i32 mask triggers an IGC FTZ bug on PVC that zeroes the low lane); neither preserves NaN cleanly (#7029 needed two icmp+select NaN-fixup lanes, so not a pure single-op path). Bypassed on Xe3P+ where the SPIR-V builtin exists. Driver/IGC-version dependent (fails on LTS stack).

### 2.4 Occupancy / launch-grid tuning (split-K, grid-stride, wg-size, grid reorder, per-kernel max-wg)
**Mechanism (five sub-levers).**
- Split-K reduction: **#1880** two-stage tiled partials for M>>N (turns ~1 workgroup into num_tile_m×num_tile_n).
- Grid-stride + occupancy-target chunk count: **#2461** FlashAttn bwd replaced fixed `num_nb_per_blk=4` with `max(N_BLOCK·HEADS·BATCH/1024,1)` and a grid-stride loop; also scoped accumulators into `{}` to cut register lifetime.
- Shrink subgroups-per-WG to cut tree-reduce barrier rounds: **#3738** caps wg_size at SIMD*4 (4 subgroups → 2 barrier rounds instead of 5), gated on `M*4 > HW_threads/2`.
- Grid reorder ("twisted grid"): **#6750** launches (1, num_blocks_m, batch·heads) for better Xe-core dispatch/L2 locality.
- Size launch grid from per-kernel `syclMaxWorkGroupSize<KernelT>` not generic `syclMaxWorkItemsPerEU`: **#1355** batch_norm; also retuned ELEMENTS_PER_WORK_ITEM 16→4 and divided ELEMENTS_PER_ITER by VEC_SIZE.
- Loop fission: **triton #7382** splits a 2-dot loop into two single-dot loops to halve live f32 accumulators + descriptors (grf_mode 256).
**Measured gains.** #1880 ~40x (PVC 9→0.21 ms); #3738 LayerNorm 1.02–2.20x / RMSNorm 0.97–1.87x (best fp16 4096: 2.20x/1.87x); #6750 ~1.05x geomean (up to 1.14–1.17x, some 0.96–0.98x regressions); #1355 1.18x ResNet50 CL bf16 (8.040→6.790 ms self-XPU); #7382 +9.6% geomean (Max1550) / +11.7% (B580), up to +26.8%; #2461 ~20% bwd [author-stated, not isolated from bundled enablement].
**Hardware.** #1880 PVC+BMG; #6750 PVC+BMG; #7382 Max1550+B580; #2461 PVC (1024 divisor "best for pvc"); #3738/#1355 unstated.
**Generalizes to.** Any norm/batchnorm/groupnorm backward weight-bias reduction (split-K); any tiled attention/GEMM bwd with fixed work quantum (grid-stride); any inter-subgroup tree-reduce (wg-size); any multi-dim-grid tiled kernel (grid reorder); fused SwiGLU/QKV/dual-GEMM MoE (loop fission).
**Gotcha.** Almost all use hand-tuned magic constants (1024 divisor PVC-only #2461; threads_per_wg=4 #3738; ELEMENTS_PER_WORK_ITEM=4 #1355; the batch==2&&heads==16 carve-out #6750 is a fragile heuristic). Smaller wg raises concurrent-WG L1/LSC pressure (#3738 RMSNorm fp32 4096 regresses 0.97x); loop fission re-loads the shared operand so it's opt-in per autotune (#7382). Split-K #1880 stores stage-1 partials in weight dtype not fp32 (accuracy TODO).

### 2.5 SLM atomic privatization
**Mechanism.** **#2294** index_add: instead of every source element hitting a global `atomicAdd` (serializing on hot gradient rows in embedding backprop), hash each dst offset into a 4096-slot SLM table (`dstOffset & (SMEM_SIZE-1)`), atomicCAS-claim a slot, accumulate hot rows with `atomicAddLocal`, then flush each occupied slot once with a single global atomic after one barrier. Collisions fall back to direct global atomic (correctness preserved).
**Measured gain.** **[unstated]** — body claims "significant improvement in high-contention" backed only by an unreadable screenshot. **Anti-signal:** CI perf-bot flagged many HuggingFace fp16/bf16 training models regressing to **0.68–0.83x** in two runs.
**Generalizes to.** scatter_add, index_reduce, embedding_bag bwd, histogram/bincount, segment reduction — any high-key-locality atomic accumulation.
**Gotcha.** Benefit is conditional on locality; >4096 distinct/colliding offsets per WG fall back to global atomics *plus* added CAS/barrier overhead — consistent with the broad regressions. Introduced build breakages (deprecated `intel::reqd_sub_group_size`, Windows ResizeKernel) fixed in follow-ups; force-merged with unresolved UT failures. **Weakest evidence in the corpus.**

### 2.6 Native subgroup primitives (redundant-compute removal)
**Mechanism.** **#3987** replaces a hand-rolled log2(sg_size) shift_group_left + functor-combine reduction tree with a single `sycl::reduce_over_group(sg, v, sycl::plus{})` that lowers to the native HW subgroup reduction, plumbed via a `native_sycl_op` type trait on the functor.
**Measured gain.** B60 (1024,16384): **1.05x FP32, 1.38x FP16, 1.34x BF16**.
**Generalizes to.** prod/min/max/argmin/argmax once they define native_sycl_op; staged [1/N].
**Gotcha.** Fast path gated to `sycl::plus` on arithmetic non-bool types; `reduce_over_group` gives wrong results when dim_x < sg_size so it's only wired into the combined group_x&&group_y path; sg_size still runtime (no unrolling yet).

### 2.7 Kernel fusion to drop HBM roundtrips / launches
**Mechanism.**
- **vllm #42497**: fuse SiLU+Mul activation with per-block FP8 quant into `ops.silu_and_mul_per_block_quant`, dropping one full HBM write+read of the BF16 intermediate.
- **vllm #40392**: torch.compile pattern-match pass fuses RoPE + `unified_mla_kv_cache_update` into one custom op (RoPE applied in-register, written straight to KV cache).
**Measured gains.** #42497: H800 MiniMax-M2 +5.6% at 8192-in (7379→7790 tok/s), +0.8–1.4% elsewhere; #40392: +1.4% throughput (workload-dependent: ~0% at short OSL, +5.1% throughput / -26% P99 TPOT at C=32/OSL=8192).
**Hardware.** #42497 H800/H200; #40392 AMD ROCm MI355X (cuda_alike gated).
**Generalizes to.** Any elementwise-then-quantize (down/up-proj) or elementwise-then-cache-write (RoPE+KV, QK-norm+RoPE) sequence.
**Gotcha.** Very narrow gating (#42497: SiLU + fp8_w8a8 + exactly [128,128] block + no LoRA + non-E8M0); gains marginal and shape/OSL-dependent. Reviewer noted a torch.compile-generated Triton kernel is likely faster than #42497's hand-fused CUDA kernel.

### 2.8 Host-overhead reduction (launch-bound paths)
**Mechanism.**
- **triton #7207**: swap slow `torch.xpu.current_stream().sycl_queue` (~4.7 µs) / `current_device()` (~0.28 µs) for C-extension `torch._C._xpu_getCurrentRawStream` / `_xpu_getDevice` (~0.08 µs each).
- **vllm #42311**: replace `einops.rearrange("... h d -> ... (h d)")` (re-parses the pattern string every call) with `flatten(-2)`.
- **vllm #39113**: replace a full-device blocking sync after each pooler D2H copy with an event-based async copy on a dedicated stream (deferred sync).
- **vllm #36612 / #39285**: route XPU ops to precompiled fused native kernels instead of forward_native / JIT-recompiling Triton chains.
**Measured gains.** #7207: 24.931→18.232 µs/launch, **1.37x** (PVC); #42311: per-op **8.23x CUDA / 21.41x CPU**, E2E eager +22% throughput (6970→8504 tok/s, RTX 4090), PPL unchanged; #39113: **+3.7%** (1050→1089 req/s). #36612/#39285 **[unstated]** (glue-only / asserted).
**Generalizes to.** Any per-launch device/stream resolution; any hot-path einops rearrange for simple reshapes; any per-step D2H copy behind a blocking sync.
**Gotcha.** Purely host-side — **only matters for launch-bound / eager-mode workloads**; #42311's win largely vanishes under CUDA graphs (default for decode), #7207 negligible for compute-bound kernels. #39113 fast path CUDA-only (cpu/xpu keep sync fallback). #36612/#39285 depend on external vllm-xpu-kernels builds; #39285 falls back to native for per-request generators.

### 2.9 Compile-time specialization to elide dead operands (bounded work)
**Mechanism.** **vllm #44109** weightless RMSNorm: add `bool HasWeight` template param + `if constexpr (HasWeight)` guards so the has_weight=False path (FlashNorm-folded checkpoints) elides the full hidden_size weight load and ×1.0 multiply at compile time, instead of feeding a dummy all-ones tensor.
**Measured gain.** Final PR **[unstated]** (benchmarks dropped in refactor); earlier A100 bf16 hidden=4096 microbench: +8.97%@1 tok, +6.24%@16, +7.54%@128, +4.72%@1024 (shrinks as more memory-bound).
**Generalizes to.** Any elementwise-affine op with optional weight/bias/scale (LayerNorm, Gemma-RMSNorm, quant kernels) — template on HasX, elide dead loads.
**Gotcha.** Only the has_weight=False path gains; weighted path untouched. Weightless _C kernel CUDA/ROCm-only (XPU falls back to native). Small bf16 drift (max_abs 0.03125, in tolerance).

### 2.10 Triton hot-loop micro-opts (int32 narrowing, drop-modulo-for-mask, cache modifiers)
**Mechanism.** **vllm #32770** MoE-LoRA: narrow offsets int64→int32, replace `%N` wrap with a bounds mask `offs_bn<N`, pass `max_loras` explicitly instead of `tl.num_programs`, add `USE_B_L2_CACHE` `.ca` modifier on expert-weight loads.
**Measured gain.** ~2.7% req/s (13.31→13.67, H800) — **all within benchmark noise; the isolated int32 run regressed (13.30→13.22)**; reviewer said modulo removal gave no measurable gain. Body over-claims optimizations (grid axis-2 reduction, unsigned compare, other=-1) absent from the merged diff.
**Generalizes to.** Any Triton GEMM/grouped-GEMM/MoE/LoRA loop.
**Gotcha.** Headline gain not robust; int32 offsets risk 2^31 overflow on very large tensors; USE_B_L2_CACHE hardcoded True. **Weak evidence.**

### 2.11 Widen vectorization cap 128b→256b (Xe3P)
**Mechanism.** **triton #6727**: raise `getMaxVecWidth` cap 128→256 bits (support256bLoadStore flag) so aligned contiguous elementwise stores coalesce into one `vector<8xi32>` message instead of two; plus a `WidenStoreEncoding` pass doubling sizePerThread on the fast axis. Gated by `ttig.support_256b_load_store` (Xe3P+).
**Measured gain.** **[unstated]** — structural claim only (store messages halved for f32/f16/i8).
**Generalizes to.** Any aligned contiguous elementwise memory op on 256b-capable HW; flows to LoadOp/DescriptorLoad/AtomicRMW; tt.load widening planned.
**Gotcha.** Xe3P+ only; requires divisibility/contiguity ≥ new spt; masked stores with alignment 1 clamp back to scalar; uses `has_256b_prefetch` as placeholder gate.

### 2.12 Cache-eviction-policy annotation
**Mechanism.** **triton #6978**: promote proven-reuse DPAS dot-operand loads to `EVICT_LAST` (stay L1-resident across the K-loop) behind a four-gate filter (cross-warp reuse, warp-broadcast factor≥2, loop-invariant addresses, 32KB/48KB byte budgets).
**Measured gain.** **+0.01% geomean across 523 configs (BMG/B580) — essentially neutral.** Conservative enablement, not a demonstrated win.
**Gotcha.** Mis-tuned budgets risk L1 over-pressure; scope deliberately narrow.

---

## 3. Bottleneck → Lever Decision Matrix

| Symptom | First-reach levers | PR evidence |
|---|---|---|
| **Memory-bandwidth bound** (high L3_WRITE, scoreboard stalls, write amplification) | Vectorize contiguous-axis IO via aligned_vector (§2.2); force store coalescing by buffering then aligned_vector store; widen vec cap to 256b on Xe3P (§2.11); fuse to drop HBM roundtrips (§2.7) | #3496 (1.95x), #1883, #2012, #3573, #42497 |
| **Matmul / DPAS underutilized, slow "transposed" or grouped GEMM** | Get onto 2D-block IO: fix stride analysis for runtime/column-major strides, cost-guard layout remat, use tensor descriptors (§2.1); loop-fission multi-dot loops (§2.4) | #6974 (up to 7.67x), #2347 (~3x), #7147, #40327, #7382 |
| **FP8/minifloat dequant dominating attention** | Replace LUT+select with single-fmul rebias (§2.3) | #7040 (-59%), #7029 (-35%) |
| **Occupancy-limited** (few workgroups, one WG for M>>N reduction, register-bound fused pipeline) | Split-K two-stage reduction; grid-stride + occupancy-target chunk count; shrink wg-size to cut barrier rounds; scope accumulators; size grid from syclMaxWorkGroupSize<KernelT> (§2.4) | #1880 (~40x), #2461, #3738, #1355, #7382 |
| **Host-overhead / launch-bound** (eager mode, tiny kernels, tight launch loops) | Fast C-ext device/stream lookup; native torch op instead of einops; deferred event-based sync; route to precompiled fused kernel (§2.8) | #7207 (1.37x), #42311 (8–21x/op), #39113, #36612, #39285 |
| **Atomic-contention scatter** (many threads → few hot rows) | SLM atomic privatization — **but verify locality first** (§2.5) | #2294 (unproven; regressed general workloads) |
| **Small-payload host↔device copy** (DMA per-descriptor-overhead bound, <28 KiB pages) | Persistent SM/EU-resident vectorized copy kernel below a size threshold + pinned-buffer pooling (§1.5) | #42212 (+105–154% req/s) |
| **Redundant reduction ALU work** | Native subgroup primitive (reduce_over_group) (§2.6) | #3987 (1.05–1.38x) |
| **Wasted optional-operand load** (dummy identity tensor) | Compile-time template specialization + if constexpr elide (§2.9) | #44109 (~5–9%) |
| **Sub-cacheline / narrow-dtype stores** | Wide 16B slice-copy fast path (§2.2) | #3496 |

---

## 4. Hardware-Specific Notes

- **PVC (Ponte Vecchio, Data Center Max 1100/1550):** DPAS-equipped, high EU count. Best target for split-K reductions (#1880: 9→0.21 ms) and the fp8-fmul dequant (#7040/#7029 primary). Watch the **IGC FTZ bug**: an i32-domain mask feeding a bf16 fmul silently zeroes the low lane on PVC (#7040) — masking must stay in i16. Occupancy-target constants are frequently tuned *only* for PVC (#2461's /1024 divisor "best for pvc", not portable). #7207 host-lookup speedup measured on Max 1100.
- **BMG / Battlemage (Arc B580, B60):** Xe2. Most torch-xpu-ops vectorization PRs report BMG numbers (#3496 B580 1.95x, #2012 ~4x, #1883, #3987 B60). Split-K #1880 also huge on BMG (8.5→0.27 ms). Loop fission #7382 slightly *higher* geomean on B580 (+11.7%) than Max1550 (+9.6%). Grid reorder #6750 and dequant #7040/#7029 confirmed **no-regression** on BMG.
- **Xe3 / Xe3P:** 256b load/store (#6727 gated on `ttig.support_256b_load_store` / `has_256b_prefetch`) and a HW SPIR-V f8-conversion builtin that **bypasses** the fmul dequant path (#7029 note) — the software converters only matter on PVC/Max and Xe2.
- **warp/subgroup = 16 (SIMD16) and SIMD32:** #3738's barrier-round math depends on SIMD width — wg_size = SIMD*4 gives 4 subgroups; at SIMD32/wg=1024 the tree-reduce is 5 rounds. `reduce_over_group` (#3987) breaks when dim_x < sg_size.
- **GRF modes:** multi-dot fused kernels run at `grf_mode 256` (#7382); the whole point of loop fission and accumulator-scoping (#2461) is that live-register/descriptor pressure caps occupancy under large-GRF mode.
- **NVIDIA / AMD (vLLM PRs):** #40327's TD path fails to compile on NVIDIA Triton 3.6 (pipeliner predicate) → XPU-only auto-enable. #42212 tuned on H100 (12 SMs, 28 KiB cliff — not portable). #40392 benchmarked on AMD MI355X (ROCM_AITER_MLA). #44109 weightless kernel CUDA/ROCm-only, XPU falls back to native.

---

## 5. Measurement Discipline — What Makes a Perf Claim Credible

Ranked from strongest to weakest evidence patterns observed:

1. **Unitrace HW counters + bandwidth + timing together (gold standard).** #3496 reported bf16 178→347 GB/s *and* L3_WRITE 8.39M→2.10M *and* SEND_ALL 4.20M→2.23M *and* 754→387 µs — the counter drop physically explains the BW gain. #1883 tied 1.4–2x latency to scoreboard stalls 831,719→497,098.
2. **IR/assembly op-count + bit-exactness + no-regression sweep.** #7040 (100→42 ops, bit-exact across all 256 fp8 bytes, ±0.5% on GEMM/FA/Softmax suites on PVC+BMG) and #7029 (22→11 ops, per-shape -21% to -35%, ±1.5% on B580). Reporting both the micro (op count) and macro (kernel latency) plus a regression sweep is highly credible.
3. **Both PVC and BMG, per-shape tables including regressions.** #1880, #1883, #6750, #7382 report per-shape numbers *and disclose the shapes that regress* (#6750 0.96–0.98x, #3738 RMSNorm fp32 0.97x, #7382 +0.3% flats). Disclosing regressions materially raises trust.
4. **Isolated op speedup + E2E with a correctness check.** #42311 (per-op 8–21x, E2E +22% throughput, PPL 19.5098→19.5100 unchanged) and #42212 (kernel BW 38 GB/s, E2E +105–154% req/s, micro-bench crossover). #42497 paired +5.6% with gsm8k 0.924→0.926.
5. **Profiler self-time breakdown.** #1355 posted the XPU profiler trace per sub-kernel (native_batch_norm 2.476→1.776 ms, stat 1.366→0.983 ms, etc.) summing to the 1.18x claim.

**Red flags to avoid (present in the corpus):**
- **Author-stated multiplier with no absolute numbers/hardware** (#3573 "2x BW eff", #1652 "10–40%", #2461 "20%") — especially when the gain is **not isolated** from bundled enablement/correctness changes (#2461's 20% rides along with BHSD enablement + a causal-mask fix).
- **Screenshot-only / no numbers in text** (#2294, #1652 — merged over reviewer requests for bandwidth data).
- **Gains inside benchmark noise** (#32770 ~2.7% with the isolated sub-change *regressing*; #6978 +0.01% geomean).
- **CI perf-bot contradicting the PR** (#2294 and #3573 both flagged broad training-model regressions the PR body didn't mention).
- **PR body over-claiming changes absent from the merged diff** (#32770 claimed grid-axis-2 reduction / unsigned compare / other=-1 that aren't in the diff).

To make a claim credible here: report **BW% or TFLOPS achieved vs peak** (not just relative speedup), back it with **unitrace counters** that explain the mechanism, run **PVC *and* BMG**, include a **regression sweep with shapes disclosed**, and **isolate the perf change** from bundled enablement/correctness edits.

---

## 6. Anti-Patterns — Perf Changes That Backfired, No-Op'd, or Regressed

1. **Optimizing the wrong layer / killing coalescing via layout remat.** RemoveLayoutConversions was byte-count-cost-blind and cloned a 2D-block descriptor load into a scatter encoding to delete a convert_layout — collapsing tile height 32→1 and producing up to 4x more messages, a **-7.8%** regression (fixed by #7147; companion #7130 prevented a **+127–325%** store slowdown). Lesson: layout/remat passes need an *encoding-aware* cost model, not a byte counter.

2. **SLM privatization without a locality guarantee.** #2294's fixed 4096-slot direct-mapped hash falls back to global atomics *plus* CAS/barrier overhead once distinct/colliding offsets exceed the table — the CI perf-bot measured broad **0.68–0.83x** regressions across HuggingFace training models. Force-merged with unresolved UT failures and two follow-up build-break fixes. Anti-pattern: shipping a contention optimization whose benefit is data-dependent without measuring the non-local case.

3. **Store vectorization that regresses real shapes.** #3573's forced store coalescing claimed 2x BW efficiency but the CI perf-outlier report flagged ~12 timm bf16 training models at **0.63–0.86x** — the win is dimsize/shape-specific, and misaligned outputs get zero benefit (silent scalar fallback).

4. **Micro-opts inside benchmark noise / that individually regress.** #32770: the isolated int32-narrowing run **regressed** (13.30→13.22), a reviewer confirmed the modulo→mask change gave no measurable gain, and the body advertised optimizations not present in the merged diff. The ~2.7% headline is not robust.

5. **Silent no-op / near-zero enablement dressed as perf.** #6978 EVICT_LAST promotion measured **+0.01% geomean** across 523 configs. #40327, #6727, #36612, #39285 all shipped with **unstated** gains (correctness matrices, structural message-count claims, or asserted "avoids recompile" with empty Test Result sections). Not wrong to merge as enablement — but the perf claim is unverified.

6. **Gains that evaporate under the real runtime mode.** #42311's 8–21x per-op host win largely **vanishes under CUDA graphs** (default for decode) because the Python overhead is captured once; #39113's fast path is CUDA-only (cpu/xpu keep the blocking sync). Host-overhead fixes only pay off in eager/launch-bound regimes.

7. **Fragile hardcoded heuristic gates.** #6750 disables the twisted grid with a literal `batch==2 && heads==16` carve-out (several shapes regress 0.96–0.98x); #3738's occupancy guard is a HW-thread proxy because LSC size can't be queried at runtime, and its PR body describes gating on `N/vec_size <= max_wg_size` while the merged code actually gates on `M*4 > HW_threads/2` — a description/implementation mismatch. PVC-tuned constants (#2461 /1024) don't port to BMG/ARL/LNL.

---

*Note on the reclassified non-perf PRs:* torch-xpu-ops #2293 (local atomic add/CAS enhancement) and #1130 (linear_int4 kernel) are enablement/primitives that *underpin* levers here (#2293's local atomics are what #2294's SLM privatization relies on); pytorch #3496/#1726/#3371 are build/correctness/naming and carry no perf lever.