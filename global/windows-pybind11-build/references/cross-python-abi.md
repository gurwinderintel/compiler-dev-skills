# Cross-Python ABI rebuild

When CMake built for Python X.Y but the runtime venv uses X.Z, relinking alone
is not enough — pybind11 embeds `PY_VERSION_HEX` at **compile time**, not link
time.

**Rule:** recompile every TU that `#include`s pybind11 headers (usually the file
with `PYBIND11_MODULE(...)` plus each `init_*` TU — typically 2-3 files). Other
backends' init files can be skipped if you'll disable those backends. Add
`-DPy_NO_LINK_LIB` — without it `Python.h` bakes `/DEFAULTLIB:pythonXY.lib` into
the .obj and the linker pulls it in regardless of the link line.

```powershell
# 1. Recompile pybind11 TUs against X.Z (keep same pybind11 include path):
cl.exe /nologo /TP -DPy_NO_LINK_LIB "-IC:\Program Files\PythonZ\Include" `
    -I<pybind11-include> <other -I flags> /Fo<out>_newver.obj /FS -c main.cc

# 2. Build a Z rsp from the Y rsp via string substitution:
$r = (Get-Content "CMakeFiles\<m>.rsp" -Raw) `
     -replace 'main\.cc\.obj','main_newver.obj' `
     -replace 'pythonXY\.lib','C:\...\pythonXZ.lib'
Set-Content "CMakeFiles\<m>_new.rsp" $r
# (copy pythonXZ.lib from Program Files\PythonZ\libs into the build dir first —
#  avoids the space in "Program Files")

# 3. Link, force-replacing the embedded Y reference:
link.exe /nologo @CMakeFiles\<m>_new.rsp /NODEFAULTLIB:pythonXY.lib pythonXZ.lib `
    /out:<m>.pyd /DLL /MACHINE:x64
```

**Verify the .pyd imports standalone before going further:**
```python
import importlib.util
spec = importlib.util.spec_from_file_location('<m>', '<m>_pyZ.pyd')
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
```
If it still says version mismatch, you missed a TU that includes pybind11.

When you **add a new .cpp file**, it must be added to the rsp — either run
`cmake --build` once to refresh, or string-edit the rsp:
`$rsp -replace '(<existing-obj>\.obj)',"`$1`n<new-obj-path>.obj"`.
