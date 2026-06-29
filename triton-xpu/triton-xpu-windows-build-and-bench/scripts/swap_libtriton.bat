@echo off
REM Swap a custom libtriton_py314.pyd into winxpu, disable AMD/NVIDIA backends,
REM source MSVC + oneAPI envs, run a benchmark.
REM
REM Run scripts\restore_winxpu.bat afterwards to undo all changes.

call "C:\Program Files (x86)\Intel\oneAPI\setvars.bat" > nul 2>&1
call "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat" > nul 2>&1

set TRITON_ROOT=C:\Repo\winxpu\Lib\site-packages\triton

REM Backup originals (idempotent)
if not exist "%TRITON_ROOT%\_C\libtriton.pyd.bak" (
    copy "%TRITON_ROOT%\_C\libtriton.pyd" "%TRITON_ROOT%\_C\libtriton.pyd.bak" > nul
)
if not exist "%TRITON_ROOT%\backends\intel\compiler.py.bak" (
    copy "%TRITON_ROOT%\backends\intel\compiler.py" "%TRITON_ROOT%\backends\intel\compiler.py.bak" > nul
)

REM Swap in custom .pyd
copy /Y "C:\Repo\triton-xpu\libtriton_py314.pyd" "%TRITON_ROOT%\_C\libtriton.pyd" > nul

REM Disable AMD and NVIDIA backends (must start with __ to skip discovery)
if exist "%TRITON_ROOT%\backends\amd"    move "%TRITON_ROOT%\backends\amd"    "%TRITON_ROOT%\backends\__amd_disabled" > nul
if exist "%TRITON_ROOT%\backends\nvidia" move "%TRITON_ROOT%\backends\nvidia" "%TRITON_ROOT%\backends\__nvidia_disabled" > nul

REM IMPORTANT: also patch backends\intel\compiler.py to (a) wire your new pass
REM into the pipeline and (b) guard any pass calls missing in your custom build.
REM See SKILL.md "Stage 3" for the patches.

REM Clear triton kernel cache
rmdir /s /q "%USERPROFILE%\.triton\cache" 2>nul

set TRITON_BACKENDS_IN_TREE=1

REM Run the benchmark (edit this line)
C:\Repo\winxpu\Scripts\python.exe %~dp0..\..\..\..\benchmark_extensive.py
