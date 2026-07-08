# Root-causing an Inductor issue

## Prove the mechanism before claiming a root cause

Before asserting "X is pruned / skipped / never runs," confirm it with a trace,
not by reading code:

- **Count the calls that matter** (e.g. wrap `benchmark_codegened_module` and
  print how many times the candidate is actually benchmarked). "Never
  benchmarked" and "benchmarked then declined" look identical in the final
  program but are opposite root causes.
- **Reproduce on a clean, pip-reinstalled package** — not your hand-edited
  site-packages. A hand-reverted file is not a clean baseline; force-reinstall
  (`pip install --force-reinstall --no-deps <pkg>==<ver> --index-url ...`) and
  re-confirm the symptom there.
- **Match the issue's exact config.** `max_autotune_gemm_backends="TRITON"` and
  `"TRITON,ATEN"` exercise different scheduler paths — `ms1` (best unfused) is
  the best Triton GEMM in the first case and the vendor GEMM in the second, so
  the fusion decision differs. Don't refute the reporter by testing a different
  scenario.
- **"Fusion/choice declined" is often correct behavior**, not a bug. Measure the
  candidate end-to-end vs the alternative before calling it a defect. A decline
  is a bug only if the declined option is actually faster.

## Monkey-patch trace

```python
import torch._inductor.scheduler as sched_module
import torch._inductor.ir as ir

_orig = sched_module.Scheduler.speedup_by_fusion
def _traced(self, node1, node2):
    result = _orig(self, node1, node2)
    is_mt = any(
        n.is_template() and isinstance(n.get_template_node(), ir.MultiTemplateBuffer)
        for n in (node1, node2))
    if is_mt:
        print(f'FUSION RESULT: {result}', flush=True)
    return result
sched_module.Scheduler.speedup_by_fusion = _traced
```

## Tuning gap vs codegen gap vs measurement bug

When a Triton kernel underperforms a vendor kernel, separate three causes —
they need different fixes:

1. **Tuning gap** — the heuristic lacks the good config. Check whether the
   winning config from a standalone benchmark is even in the template's config
   list; if not, add it and re-measure.
2. **Codegen gap** — the config exists but the generated kernel is slow (missing
   a backend knob, e.g. a large-register-file / warp-count flag the standalone
   benchmark sets but the template never plumbs through).
3. **Measurement bug** — the autotuner's *measured* times aren't physical (far
   slower than the FLOP count allows, or the same config timing differently
   across runs). Sanity-check one autotune timing against a standalone benchmark
   of the identical config. If they disagree wildly, the autotuner is picking on
   noise — fix the measurement first; adding configs won't help.
