---
name: pytorch-xpu-dev
description: >-
  Develop, debug, and test PyTorch on Intel XPU (GPU). Use when: building
  PyTorch from source for XPU; debugging torch.xpu failures vs CPU fallback;
  working in torch/_inductor Intel-specific codepaths; writing or fixing XPU
  ops in aten/src/ATen/native/xpu; running xpu test suites; or contributing
  a fix to pytorch/pytorch that targets Intel GPU.
---

# PyTorch Intel XPU Development

## Build PyTorch for XPU (from source)

```bash
git clone https://github.com/pytorch/pytorch.git
cd pytorch
git submodule update --init --recursive

# Intel XPU build requires oneAPI and intel-extension-for-pytorch (IPEX)
# Source oneAPI first:
source /opt/intel/oneapi/setvars.sh   # Linux
# or Windows: propagate via cmd /c as in windows-pybind11-build skill

pip install -r requirements.txt
USE_XPU=1 python setup.py develop
```

On Windows — same junction + patch pattern as `windows-pybind11-build`:
```powershell
$e = cmd /c '"C:\...\vcvars64.bat" >nul 2>&1 && set' 2>&1
$e | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') {
    [System.Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process') } }
$env:USE_XPU = "1"
python setup.py develop
```

## Run XPU tests

```bash
# Single op test:
python test/test_ops.py -k "test_add" --device xpu

# XPU-specific suite:
python test/xpu/test_ops_xpu.py

# Inductor XPU:
python test/inductor/test_torchinductor_dynamic_shapes.py --device xpu

# Run with verbose logging:
TORCH_LOGS="+inductor" python test/...
```

## Debug: XPU vs CPU fallback

When an op silently falls back to CPU:
```python
import torch
torch.xpu.set_device(0)

# Enable fallback warnings:
torch.xpu.set_sync_debug_mode(1)  # raises on sync

# Check where a tensor actually lives:
t = torch.randn(4, device='xpu')
print(t.device)    # xpu:0 if correct

# Trace which ops ran on XPU:
with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.XPU]) as p:
    result = model(input)
print(p.key_averages().table(sort_by="xpu_time_total"))
```

## Inductor Intel XPU codepath

Key files:
- `torch/_inductor/codegen/xpu/` — XPU kernel codegen
- `torch/_inductor/scheduler.py` — scheduling decisions affecting XPU
- `torch/csrc/xpu/` — C++ XPU backend
- `aten/src/ATen/native/xpu/` — XPU op implementations

When adding a new XPU op:
1. Implement in `aten/src/ATen/native/xpu/<OpName>.cpp`
2. Register in `aten/src/ATen/native/xpu/XPUFallback.template`
3. Add test in `test/xpu/test_ops_xpu.py`
4. Verify fallback is NOT triggered for your op after the fix

## Contributing to pytorch/pytorch

PyTorch uses `mypy`, `flake8`, and `clang-format`. Before pushing:
```bash
python -m mypy torch/_inductor/codegen/xpu/
flake8 torch/_inductor/codegen/xpu/
```

PR template requires: description, test plan, `cc @XPU-maintainers`.
CI runs on Linux x86 by default — XPU-specific tests need the XPU label
added by a maintainer.

## Anti-patterns

- Running XPU tests without sourcing oneAPI — silent SYCL init failures
- Forgetting `--device xpu` in pytest — tests pass on CPU and you miss regressions
- Mixing `torch.cuda` and `torch.xpu` APIs — they're not interchangeable
