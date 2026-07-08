---
name: inductor-issue-to-pr
description: >-
  End-to-end fix for a PyTorch Inductor issue on Intel XPU: reproduce from a
  GitHub issue, root-cause in Inductor codepaths, patch the installed env to
  test, PR to the internal PyTorch repo, and post findings upstream. Use when a
  bug filed against intel-xpu-backend-for-triton traces to torch/_inductor and
  you need to fix it without a full rebuild.
---

# Inductor Issue-to-PR Workflow

## 1. Reproduce from the issue

```bash
gh issue view <N> --repo intel/intel-xpu-backend-for-triton --json title,body
export TORCH_COMPILE_DEBUG=1
python repro.py
```
For GEMM/autotune issues, match the reporter's config exactly:
```python
import torch._inductor.config as config
config.max_autotune = True
config.max_autotune_gemm_backends = "TRITON,ATEN"   # differs from "TRITON" — see refs
config.benchmark_epilogue_fusion = True
```
Profile to see which kernels actually run (`torch.profiler`, sort by
`xpu_time_total`).

## 2. Identify root cause in Inductor

Key files:
- `torch/_inductor/scheduler.py` — fusion decisions, epilogue benchmarking
- `torch/_inductor/select_algorithm.py` — autotuning, kernel selection
- `torch/_inductor/kernel/mm.py` — MM lowering and template dispatch

**Prove the mechanism before claiming a root cause** — a plausible cause is not a
verified one. The discipline (trace-don't-read, clean-reinstall baseline,
match-exact-config, "decline is often correct"), the monkey-patch trace snippet,
and the tuning-gap vs codegen-gap vs measurement-bug triage →
`references/rootcause-analysis.md`.

## 3. Patch the installed env (no rebuild)

Edit site-packages directly, clear caches, verify import — canonical procedure in
[[pytorch-xpu-dev]] ("Patch installed environment"). Also clear the .pyc:
`find $(python -c "import torch;print(torch.__path__[0])") -name "*.pyc" -path "*scheduler*" -delete`.

## 4. Validate the fix

```bash
rm -rf /tmp/torchinductor_$(whoami) && python repro.py
# Before: FusionResult(should_fuse=False) — fused kernel never tried
# After:  FusionResult(callable_fn=...) — fused kernel benchmarked
```

## 5. PR to the internal PyTorch repo

`intel-innersource/frameworks.ai.pytorch.private-gpu`, base **`master_next`**
(tracks the installed version — confirm the target line exists on that branch).
PR title `[Inductor] <title>`, body with `Fixes: <upstream-issue-URL>`. Mechanics
→ [[intel-xpu-pr-review]] ("Intel internal PyTorch repo workflow").

## 6. Post findings to the upstream issue

`gh issue comment <N> --repo intel/intel-xpu-backend-for-triton --body "<analysis>"`
— root-cause location, what's wrong, what the fix is. No AI attribution.

## 7. Also add a Triton-repo patch (portability)

Create `scripts/patch/<N>-<desc>.patch`, register with
`echo 'apply_patch patch/<N>-<desc>.patch' >> scripts/patch-pytorch.sh`.

## Anti-patterns

- Full rebuild for a Python-only change — waste of 30+ minutes.
- Copying `scheduler.py` across branches without version-compat check.
- Forgetting to clear `/tmp/torchinductor_*` — stale cache masks the fix.
- Posting a root cause before a trace confirms the mechanism.
- Refuting an issue by testing a different backend config than the reporter used.
- Assuming a slow Triton kernel needs more configs before checking the
  autotuner's measured times are physical.
