# Experiment #1: TRITON_INTEL_ENABLE_BLOCK_IO_ALL_LAYOUTS — measured on Arc Pro B60

**Setup:** triton-xpu 3.7.1 (Intel backend), pin 3b12b7a; bmg venv; median of 50, 20 warmup, fresh cache per run.

**Results (achieved bandwidth):**
| Kernel | FLAG=0 | FLAG=1 | Δ |
|---|---|---|---|
| RMSNorm [8192,4096] fp16 (raw ptr+offset) | 361.3 GB/s | 361.7 GB/s | noise |
| RMSNorm [16384,4096] | 377.3 | 377.4 | noise |
| copy2d [4096,4096] block-ptr | 326.3 GB/s | 326.3 GB/s | 0 |
| copy2d [8192,4096] block-ptr | 306.1 | 306.5 | noise |

**Verdict: NULL on the constructed cases — and verified WHY via IR, not assumed.**
- The flag gates `MaterializeBlockPointer`/`isBlockIOCandidate`, which normally rejects
  **non-DPAS blocked layouts** and forces scatter/gather. The override makes those use 2D-block.
- IR inspection (ttgir): my block-pointer copy2d already shows `block_io: 3` with the flag OFF —
  block-pointer loads are the natural, already-enabled case, so the flag has nothing to change.
- The raw-pointer RMSNorm never becomes a materializable block pointer at all → flag inapplicable.

**What this means:** the study's hypothesis (§1.3) is real but the win requires a kernel that
(a) uses a NON-block-pointer blocked-layout load that (b) currently falls to scatter/gather.
A simple RMSNorm/copy does NOT reproduce that — the compiler already handles block pointers.
Reproducing the flag's benefit needs a kernel where isBlockIOCandidate rejects the layout today
(e.g. a reduction/gather with a blocked encoding feeding a non-dot consumer). That is a larger
harness than a cheap flag-flip, contradicting the study's "low effort" rating for arbitrary kernels.

**Honest takeaway:** "flip a flag" is only low-effort if you already have a kernel on the rejected
path. On the common dense kernels I could build quickly, the 2D-block path is already active, so
the flag is a no-op. Not a negative result about the technique — a scoping correction.

---

# Experiment #2: TRITON_INTEL_ENABLE_CODE_SINKING — NOT TESTABLE on this build

The CodeSinking pass (PR #7250) is NOT present in the pinned runtime triton-xpu (3.7.1,
pin 3b12b7a) — `grep` for CODE_SINKING/CodeSinking in the installed package returns nothing.
Testing it would require rebuilding triton-xpu from a newer commit. Deferred; not a null result,
just out of reach without a triton rebuild.

# Meta-lesson
Both "cheap flag-flip" experiments from the study's backlog turned out NOT cheap on this exact
build: #1's flag is a no-op unless you already have a kernel on the scatter/gather-rejected path,
and #2's flag doesn't exist in the pinned build. Verifying the path is exercised (via IR) BEFORE
claiming a result caught #1; checking the flag exists caught #2. The genuinely measurable
backlog items here are the ones with a concrete target kernel already on the slow path — not
speculative global flags.

---

# Experiment #5 (SPLIT_K MoE): SCOPING CORRECTION — SPLIT_K is a dead constexpr, not a tunable

Investigated the runtime vLLM fused_moe (intel fork, fused_moe.py). Findings from source:
- `fused_moe_kernel` takes `SPLIT_K: tl.constexpr` (lines 101, 339) but the K-loop
  (`for k in range(0, cdiv(K, BLOCK_SIZE_K))`, ~line 216) iterates the FULL K in one program
  — no `pid_k` start offset, no stride-by-SPLIT_K, no cross-partition reduction.
- The launch grid (line 796) is 1-D: `cdiv(EM,BM) * cdiv(N,BN)` — it has NO SPLIT_K axis.
- Line 803 hard-forces `config["SPLIT_K"] = 1` right before launch.

**Verdict:** SPLIT_K is vestigial/dead in this kernel. Enabling SPLIT_K>1 is NOT an
"enable + autotune" config change (as the study §1.10 implied) — it requires REWRITING the
kernel: add a K-partition program dimension to the grid, offset/stride the K-loop by pid_k,
and add an atomic-add or workspace reduction to stitch partials (Xe atomic_add throughput
unproven). That is medium/high kernel-authoring effort with real correctness risk, not a quick win.

**Meta-lesson (consistent with exp #1/#2):** the study's git-mined "SPLIT_K:1 hardcoded" signal
was REAL, but its implied effort ("enable and sweep") was wrong — the hardcode exists precisely
BECAUSE the kernel can't do split-K. Reading the autotune-config diff is not enough; you must
read the KERNEL BODY to know whether a config knob is live. Three backlog items now checked,
three "cheap" ratings corrected — the actual cheap-and-measurable XPU wins require a target
kernel that already implements the mechanism, not a flag/config toggle.
