---
name: windows-pybind11-build
description: >-
  Generic Windows pybind11 build mechanics. Use when: WinError 1314 on
  `pip install -e .` (needs the mklink /J junction workaround); "Python version
  mismatch" on import (cross-Python ABI); a custom .pyd breaks sibling-backend
  auto-discovery; or LNK1104 on a partial path (RSP line-length). Triton-specific
  loop → [[triton-xpu-windows-build-and-bench]].
---

# Windows pybind11 — no admin, 20 s inner loop

## Bootstrap: junctions instead of symlinks (one-time)

`pip install -e .` needs `Path.symlink_to()` → admin → WinError 1314. Use
junctions (no privilege):

```bash
cmd //c "mklink /J python\\<dst> third_party\\<src>"   # once per link
```

Patch **every** `update_symlink` helper — often two copies (`setup.py` and
`python/build_helpers.py`). Patching only one fails the second with
`OSError: Cannot call rmtree on a symbolic link` (junctions return
`is_symlink()==False`, so code falls into `shutil.rmtree`). Full patch body →
`references/junction-bootstrap.md`.

Build venv needs `requirements.txt` only — GPU runtime deps (~2 GB) aren't needed
to compile.

## Single-file recompile (20 s)

1. **Get the compile command:**
   `grep -A2 "MyFile.cpp" <build>/compile_commands.json`
2. **Run in PowerShell with MSVC env** (source `vcvars64.bat`, paste the
   `cl.exe … -c MyFile.cpp` line):
   ```powershell
   $e = cmd /c "`"C:\...\vcvars64.bat`" >nul 2>&1 && set" 2>&1
   foreach ($l in $e) { if ($l -match "^([^=]+)=(.*)$") {
       [System.Environment]::SetEnvironmentVariable($matches[1],$matches[2],"Process") } }
   Set-Location <build>
   cl.exe /nologo /TP ... -c MyFile.cpp
   ```
3. **Relink:**
   `link.exe /nologo @CMakeFiles\<target>.rsp /out:<out>.pyd /DLL /MACHINE:x64 /DEBUG`

**RSP line-length:** `link.exe` silently truncates RSP lines >32 KB → `LNK1104`
on a partial path. Fix: `sed -i 's/  /\n/g' CMakeFiles/<target>.rsp`.

## Two deeper procedures (read on demand)

- **Cross-Python ABI rebuild** — CMake built for Python X.Y, runtime venv uses
  X.Z; relinking alone fails because pybind11 embeds `PY_VERSION_HEX` at compile
  time. → `references/cross-python-abi.md`.
- **Install a custom .pyd into a runtime venv** without breaking sibling-backend
  auto-discovery. → `references/venv-swap.md`.

## Anti-patterns

- Relink-only for a Python ABI change — must recompile pybind11 TUs.
- `_disabled` (one underscore) — discovery skips `__` (two); one is NOT skipped.
- Copying source-tree `compiler.py` wholesale — it uses newer attrs the venv lacks.
- `cmake --build` to regenerate an RSP — triggers reconfigure, hits junction errors.
