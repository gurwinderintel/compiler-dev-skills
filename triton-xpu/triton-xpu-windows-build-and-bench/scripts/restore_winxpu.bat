@echo off
REM Undo what swap_libtriton.bat did. Run this when you're done benchmarking.

set TRITON_ROOT=C:\Repo\winxpu\Lib\site-packages\triton

REM Restore .pyd
if exist "%TRITON_ROOT%\_C\libtriton.pyd.bak" (
    copy /Y "%TRITON_ROOT%\_C\libtriton.pyd.bak" "%TRITON_ROOT%\_C\libtriton.pyd" > nul
    echo Restored libtriton.pyd
)

REM Restore compiler.py
if exist "%TRITON_ROOT%\backends\intel\compiler.py.bak" (
    copy /Y "%TRITON_ROOT%\backends\intel\compiler.py.bak" "%TRITON_ROOT%\backends\intel\compiler.py" > nul
    echo Restored compiler.py
)

REM Re-enable backends
if exist "%TRITON_ROOT%\backends\__amd_disabled" (
    move "%TRITON_ROOT%\backends\__amd_disabled" "%TRITON_ROOT%\backends\amd" > nul
    echo Re-enabled AMD backend
)
if exist "%TRITON_ROOT%\backends\__nvidia_disabled" (
    move "%TRITON_ROOT%\backends\__nvidia_disabled" "%TRITON_ROOT%\backends\nvidia" > nul
    echo Re-enabled NVIDIA backend
)

rmdir /s /q "%USERPROFILE%\.triton\cache" 2>nul
echo Done.
