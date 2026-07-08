# Build PyTorch for XPU from source

Intel XPU build requires oneAPI and intel-extension-for-pytorch (IPEX).

```bash
git clone https://github.com/pytorch/pytorch.git && cd pytorch
git submodule update --init --recursive
source /opt/intel/oneapi/setvars.sh     # Linux — source oneAPI first
pip install -r requirements.txt
USE_XPU=1 python setup.py develop
```

On Windows — same junction + patch pattern as [[windows-pybind11-build]]:
```powershell
$e = cmd /c '"C:\...\vcvars64.bat" >nul 2>&1 && set' 2>&1
$e | ForEach-Object { if ($_ -match '^([^=]+)=(.*)$') {
    [System.Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process') } }
$env:USE_XPU = "1"
python setup.py develop
```

## Contributing to pytorch/pytorch (upstream)

Uses `mypy`, `flake8`, `clang-format`. Before pushing:
```bash
python -m mypy torch/_inductor/codegen/xpu/
flake8 torch/_inductor/codegen/xpu/
```
PR template requires description, test plan, `cc @XPU-maintainers`. CI runs
Linux x86 by default — XPU tests need the XPU label added by a maintainer.
