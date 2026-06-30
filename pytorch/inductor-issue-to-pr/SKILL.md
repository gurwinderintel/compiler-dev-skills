---
name: inductor-issue-to-pr
description: >-
  End-to-end workflow for fixing PyTorch Inductor issues on Intel XPU: reproduce
  from a GitHub issue, identify root cause in Inductor codepaths, patch the
  installed environment to test, push a PR to the internal PyTorch repo, and
  post findings to the upstream Triton issue. Use when: a bug is filed against
  intel-xpu-backend-for-triton that traces to torch/_inductor; you need to fix
  Inductor behavior for XPU and validate without a full PyTorch rebuild.
---

# Inductor Issue-to-PR Workflow

## Step 1: Reproduce from the issue

```bash
# Fetch issue details
gh issue view <N> --repo intel/intel-xpu-backend-for-triton --json title,body

# Create repro script from the issue's code snippet
# Run with debug enabled:
export TORCH_COMPILE_DEBUG=1
python repro.py
```

Key configs to enable for GEMM/autotune issues:
```python
import torch._inductor.config as config
config.max_autotune = True
config.max_autotune_gemm_backends = "TRITON,ATEN"
config.benchmark_epilogue_fusion = True
```

Profile to see which kernels actually run:
```python
from torch.profiler import profile, ProfilerActivity
with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.XPU]) as prof:
    for _ in range(10):
        y = fn(x, w, b)
    torch.xpu.synchronize()
print(prof.key_averages().table(sort_by="xpu_time_total", row_limit=10))
```

## Step 2: Identify root cause in Inductor

Key Inductor files for GEMM/fusion issues:
- `torch/_inductor/scheduler.py` — fusion decisions, epilogue benchmarking
- `torch/_inductor/select_algorithm.py` — autotuning, kernel selection
- `torch/_inductor/config.py` — all config knobs
- `torch/_inductor/kernel/mm.py` — MM lowering and template dispatch

Trace the decision path with monkey-patching:
```python
import torch._inductor.scheduler as sched_module
import torch._inductor.ir as ir

_orig = sched_module.Scheduler.speedup_by_fusion
def _traced(self, node1, node2):
    # inspect multi-template decisions
    result = _orig(self, node1, node2)
    is_mt = any(
        n.is_template() and isinstance(n.get_template_node(), ir.MultiTemplateBuffer)
        for n in (node1, node2)
    )
    if is_mt:
        print(f'FUSION RESULT: {result}', flush=True)
    return result
sched_module.Scheduler.speedup_by_fusion = _traced
```

### Prove the mechanism before claiming a root cause

A plausible-sounding root cause is not a verified one. Before asserting "X is
pruned / skipped / never runs," confirm it with a trace, not by reading code:

- Count the calls that matter (e.g. wrap `benchmark_codegened_module` and print
  how many times the candidate is actually benchmarked). "Never benchmarked" and
  "benchmarked then declined" look identical in the final program but are
  opposite root causes.
- Reproduce on a **clean, pip-reinstalled** package — not your hand-edited
  site-packages. A hand-reverted file is not a clean baseline; force-reinstall
  (`pip install --force-reinstall --no-deps <pkg>==<ver> --index-url ...`) and
  re-confirm the symptom there.
- Match the issue's exact config. `max_autotune_gemm_backends="TRITON"` and
  `"TRITON,ATEN"` exercise different scheduler paths — `ms1` (best unfused) is
  the best Triton GEMM in the first case and the vendor GEMM in the second, so
  the fusion decision differs. Don't refute the reporter's scenario by testing
  a different one.
- "Fusion/choice declined" is often **correct behavior**, not a bug. Measure the
  candidate end-to-end vs the alternative before calling it a defect. A decline
  is a bug only if the declined option is actually faster.

### Tuning gap vs codegen gap vs measurement bug

When a Triton kernel underperforms a vendor kernel, separate three causes before
proposing a fix — they need different fixes:

1. **Tuning gap** — the heuristic lacks the good config. Check whether the
   winning config from a standalone benchmark is even in the template's config
   list; if not, add it and re-measure.
2. **Codegen gap** — the config exists but the generated kernel is slow (missing
   a backend knob, e.g. a large-register-file / warp-count flag the standalone
   benchmark sets but the template never plumbs through).
3. **Measurement bug** — the autotuner's *measured* times are not physical
   (e.g. far slower than the FLOP count allows, or the same config timing
   differently across runs). Sanity-check one autotune timing against a
   standalone benchmark of the identical config. If they disagree wildly, the
   autotuner is picking on noise and adding configs won't help — fix the
   measurement first.

## Step 3: Patch the installed environment (no rebuild)

For Python-only Inductor changes, patch the installed site-packages directly:

```bash
# Find the installed file
python -c "import torch._inductor.scheduler as s; import inspect; print(inspect.getfile(s))"

# Verify torch version and git commit
python -c "import torch; print(torch.__version__, torch.version.git_version)"

# Edit in place — no rebuild needed for pure Python changes
# Clear the inductor cache after patching:
rm -rf /tmp/torchinductor_$(whoami)

# Also clear any .pyc cache:
find $(python -c "import torch; print(torch.__path__[0])") -name "*.pyc" -path "*scheduler*" -delete
```

If the installed torch gets corrupted, reinstall from the XPU index:
```bash
pip install torch==<version>+xpu --index-url https://download.pytorch.org/whl/test/xpu
```

## Step 4: Validate the fix

```bash
# Clear cache and run
rm -rf /tmp/torchinductor_$(whoami)
python repro.py

# Compare before/after behavior:
# - Before: FusionResult(should_fuse=False) — fused kernel never tried
# - After: FusionResult(callable_fn=<benchmark_when_ready>) — fused kernel benchmarked
```

## Step 5: Push PR to internal PyTorch repo

The internal PyTorch repo is at `intel-innersource/frameworks.ai.pytorch.private-gpu`.

```bash
PYTORCH_DIR=/home/gurwinde/frameworks.ai.pytorch.private-gpu

# Find the matching branch — master_next tracks the installed version
git -C $PYTORCH_DIR checkout master_next

# Verify the same line exists
grep -n "<pattern>" $PYTORCH_DIR/torch/_inductor/scheduler.py

# Apply the fix, create branch, commit, push
git -C $PYTORCH_DIR checkout -b fix/<issue-number>-<short-desc>
# ... edit ...
git -C $PYTORCH_DIR add torch/_inductor/scheduler.py
git -C $PYTORCH_DIR commit -m "[Inductor] <description>

Fixes: https://github.com/intel/intel-xpu-backend-for-triton/issues/<N>"

git -C $PYTORCH_DIR push -u origin fix/<issue-number>-<short-desc>

# Create PR against master_next
gh pr create --repo intel-innersource/frameworks.ai.pytorch.private-gpu \
  --base master_next \
  --title "[Inductor] <title>" \
  --body "..."
```

## Step 6: Post findings to the upstream issue

```bash
gh issue comment <N> --repo intel/intel-xpu-backend-for-triton --body "<analysis>"
```

Keep comments technical and concise: state the root cause location, what's wrong,
and what the fix is. No AI attribution lines.

## Step 7: Also create a patch for intel-xpu-backend-for-triton

For portability, add the fix as a patch in the Triton repo:

```bash
# Create patch file
cat > scripts/patch/<N>-<desc>.patch << 'EOF'
diff --git a/torch/_inductor/scheduler.py b/torch/_inductor/scheduler.py
...
EOF

# Register in patch-pytorch.sh
echo 'apply_patch patch/<N>-<desc>.patch' >> scripts/patch-pytorch.sh
```

## Anti-patterns

- Full PyTorch rebuild for Python-only Inductor changes — waste of 30+ minutes
- Copying scheduler.py from a different branch without checking version compat —
  newer branches reference config keys that don't exist in the installed version
- Forgetting to clear `/tmp/torchinductor_*` — stale cache masks your fix
- Posting "Generated with Claude Code" or AI attribution on PRs/comments
- Patching without verifying `python -c "import torch._inductor.scheduler"` still works
- Posting a root cause before tracing confirms the mechanism — "looks like it's
  pruned" is a hypothesis, not a finding
- Refuting an issue by testing a different backend config than the reporter used
- Assuming a slow Triton kernel needs more configs before checking the
  autotuner's measured times are physical
