---
name: pytorch-xpu-dev
description: >-
  Build, test, and debug PyTorch on Intel XPU. Use when: a tensor ended up on
  CPU instead of XPU; a torch.xpu op fails or gives wrong results; working in
  torch/_inductor Intel codepaths; adding/fixing an XPU op in aten/native/xpu;
  or you need to patch the installed torch without a 30-min rebuild. Canonical
  home for "patch installed env". Inductor bug→PR flow → [[inductor-issue-to-pr]].
---

# PyTorch Intel XPU Development

## Internal PyTorch repo

`intel-innersource/frameworks.ai.pytorch.private-gpu`.
- **Default branch `master_next`** — tracks the installed XPU wheel version.
- **`main`** — periodic merges from `v0.1.0_next`, NOT the same as `master_next`.
- XPU-specific fixes go here, not upstream `pytorch/pytorch`.

```bash
# Find which branch matches your installed torch:
python -c "import torch; print(torch.__version__, torch.version.git_version)"
# master_next typically matches the installed 2.12.1+xpu wheel
```

## Patch installed environment (no rebuild) — canonical

For Python-only Inductor changes, edit site-packages directly — no 30-min rebuild:

```bash
# Find the installed file:
python -c "import torch._inductor.scheduler as s, inspect; print(inspect.getfile(s))"
# Edit in place, then clear caches:
rm -rf /tmp/torchinductor_$(whoami)
# Verify import still works (catches version mismatches):
python -c "import torch._inductor.scheduler"
```

**Warning:** never copy `scheduler.py` from a different branch without verifying
compat — newer branches reference config keys the installed version lacks (e.g.
`config.epilogue_fusion_with_atomic_add`, `config.triton.nested_reduction`).

If installed torch gets corrupted:
`pip install torch==2.12.1+xpu --index-url https://download.pytorch.org/whl/test/xpu`.

## Run XPU tests

```bash
python test/test_ops.py -k "test_add" --device xpu     # single op
python test/xpu/test_ops_xpu.py                         # XPU suite
TORCH_LOGS="+inductor" python test/inductor/test_torchinductor_dynamic_shapes.py --device xpu
```

## Debug: XPU vs CPU fallback

```python
import torch; torch.xpu.set_device(0)
t = torch.randn(4, device='xpu'); print(t.device)   # xpu:0 if correct
with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.XPU]) as p:
    result = model(input)
print(p.key_averages().table(sort_by="xpu_time_total"))
```

## Inductor Intel XPU codepaths

- `torch/_inductor/codegen/xpu/` — XPU kernel codegen
- `torch/_inductor/scheduler.py` — scheduling decisions affecting XPU
- `aten/src/ATen/native/xpu/` — XPU op implementations

Adding a new XPU op: implement in `aten/src/ATen/native/xpu/<Op>.cpp`, register
in `XPUFallback.template`, add test in `test/xpu/test_ops_xpu.py`, verify
fallback is NOT triggered after the fix.

## Building from source / contributing

From-source XPU build (oneAPI, IPEX, `USE_XPU=1`, Windows junctions) →
`references/build-from-source.md`. Contribution loop → [[ci-driven-iteration]];
PR handling → [[upstream-pr-lifecycle]] (internal repo: base `master_next`).

## Anti-patterns

- Running XPU tests without sourcing oneAPI — silent SYCL init failures.
- Forgetting `--device xpu` in pytest — tests pass on CPU, you miss regressions.
- Mixing `torch.cuda.*` and `torch.xpu.*` APIs — not interchangeable.
