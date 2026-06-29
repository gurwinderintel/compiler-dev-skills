---
name: windows-pybind11-build
description: >-
  Generic Windows pybind11 build mechanics — not project-specific. Use when:
  WinError 1314 (mklink /J junction workaround); cross-Python ABI mismatch
  causing "Python version mismatch" on import; sibling-backend auto-discovery
  breaking a custom .pyd install; or RSP line-length causing silent LNK1104.
  For Triton-specific rebuild workflow, use triton-xpu-windows-build-and-bench.
---

# Windows pybind11 — no admin, 20 s inner loop

## Bootstrap: junctions instead of symlinks (one-time)

`pip install -e .` needs `Path.symlink_to()` which requires admin → WinError
1314. Use junctions (no privilege needed):

```bash
cmd //c "mklink /J python\\<dst> third_party\\<src>"   # once per link
```

Patch **every** `update_symlink` helper — often two copies (`setup.py` and
`python/build_helpers.py`). Patching only one fails the second with
`OSError: Cannot call rmtree on a symbolic link` (junctions return
`is_symlink()==False` so code falls into `shutil.rmtree`).

```python
def update_symlink(link_path, source_path):
    source_path, link_path = Path(source_path), Path(link_path)
    if os.name == "nt":
        if os.path.isdir(link_path) and os.path.isjunction(link_path):
            try:
                if Path(os.readlink(link_path)).resolve() == source_path.absolute().resolve():
                    return
            except OSError: pass
            os.rmdir(link_path)
        elif link_path.is_symlink(): link_path.unlink()
        elif link_path.exists(): shutil.rmtree(link_path)
        link_path.absolute().parent.mkdir(parents=True, exist_ok=True)
        subprocess.check_call(["cmd", "/c", "mklink", "/J",
                               str(link_path), str(source_path.absolute())],
                              stdout=subprocess.DEVNULL)
    else:
        if link_path.is_symlink(): link_path.unlink()
        link_path.symlink_to(source_path.absolute(), target_is_directory=True)
```

Build venv: `requirements.txt` only — GPU runtime deps (~2 GB) are NOT needed
to compile.

## Single-file recompile (20 s)

1. **Get the compile command:** `grep -A2 "MyFile.cpp" <build>/compile_commands.json`
2. **Run in PowerShell with MSVC env:**

```powershell
$e = cmd /c "`"C:\...\vcvars64.bat`" >nul 2>&1 && set" 2>&1
foreach ($l in $e) { if ($l -match "^([^=]+)=(.*)$") {
    [System.Environment]::SetEnvironmentVariable($matches[1],$matches[2],"Process") } }
Set-Location <build>
cl.exe /nologo /TP ... -c MyFile.cpp   # paste from compile_commands.json
```

3. **Relink:** `link.exe /nologo @CMakeFiles\<target>.rsp /out:<out>.pyd /DLL /MACHINE:x64 /DEBUG`

**RSP line-length:** `link.exe` silently truncates RSP lines >32 KB.
Symptom: `LNK1104` on a partial path. Fix: `sed -i 's/  /\n/g' CMakeFiles/<target>.rsp`

## Cross-Python ABI rebuild

When CMake built for Python X.Y but runtime venv uses X.Z, relinking alone is
not enough — pybind11 embeds `PY_VERSION_HEX` at compile time.

**Rule:** recompile every TU that `#include`s pybind11 headers (usually just
`main.cc` + the project binding file). Add `-DPy_NO_LINK_LIB` — without it
`Python.h` bakes `/DEFAULTLIB:pythonXY.lib` into the .obj.

```powershell
cl.exe /nologo /TP -DPy_NO_LINK_LIB "-IC:\Program Files\PythonZ\Include" `
    -I<pybind11-include> <other -I flags> /Fo<out>_newver.obj /FS -c main.cc
# Build patched RSP:
$r = (Get-Content "CMakeFiles\<m>.rsp" -Raw) -replace 'main\.cc\.obj','main_newver.obj' `
                                              -replace 'pythonXY\.lib','C:\...\pythonXZ.lib'
Set-Content "CMakeFiles\<m>_new.rsp" $r
link.exe /nologo @CMakeFiles\<m>_new.rsp /NODEFAULTLIB:pythonXY.lib pythonXZ.lib /out:<m>.pyd /DLL /MACHINE:x64
```

## Install custom .pyd into runtime venv

1. Back up: `cp <venv>/.../<m>.pyd{,.bak}` and `compiler.py{,.bak}`
2. Disable incompatible backends — discovery skips dirs starting with `__`
   (single `_` is NOT skipped):
   `mv <venv>/.../backends/amd{,__disabled}`
3. Copy .pyd: `cp <m>.pyd <venv>/.../<m>.pyd`
4. Patch installed Python files with `hasattr` guards (don't copy source-tree
   file wholesale — it uses newer API the venv may not have)
5. Clear kernel cache: `rm -rf "$USERPROFILE/.triton/cache"`
6. Restore when done: reverse steps 1-2

## Anti-patterns

- Relink-only for Python ABI change — must recompile pybind11 TUs.
- `_disabled` (one underscore) — not skipped by discovery; must be `__`.
- Copying source-tree compiler.py wholesale — it uses newer knobs attrs.
- `cmake --build` to regenerate RSP — triggers reconfigure, hits junction errors.
