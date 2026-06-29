# Template: recompile a single .cpp and relink libtriton.pyd + triton-opt.exe.
# Use when CMake is configured for the same Python the runtime uses.
# Edit the cl.exe line below: copy it from build/.../compile_commands.json
# for the file you're rebuilding.

$ErrorActionPreference = "Stop"

$vsPath = "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
$envOutput = cmd /c "`"$vsPath`" >nul 2>&1 && set" 2>&1
foreach ($line in $envOutput) {
    if ($line -match "^([^=]+)=(.*)$") {
        [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process")
    }
}

Set-Location "C:\Repo\triton-xpu\build\cmake.win-amd64-cpython-3.13"

Write-Host "=== Compiling MyPass.cpp ==="
# Paste the cl.exe line from compile_commands.json here, with the same
# /Fo<obj> path so the relink picks it up automatically.
cl.exe /nologo /TP `
    -IC:\Repo\triton-xpu\build\cmake.win-amd64-cpython-3.13\third_party\intel\lib\TritonIntelGPUTransforms `
    -IC:\Repo\triton-xpu\third_party\intel\lib\TritonIntelGPUTransforms `
    -IC:\Repo\triton-xpu\include `
    -IC:\Repo\triton-xpu\. `
    -IC:\Users\gurwinde\.triton\llvm\llvm-62b7cf96-windows-x64-2\include `
    -IC:\Repo\triton-xpu\build\cmake.win-amd64-cpython-3.13\include `
    -IC:\Repo\triton-xpu\third_party `
    -IC:\Repo\triton-xpu\build\cmake.win-amd64-cpython-3.13\third_party `
    -IC:\Repo\triton-xpu\python\src `
    -IC:\Repo\triton-xpu\third_party\intel\include `
    -IC:\Repo\triton-xpu\build\cmake.win-amd64-cpython-3.13\third_party\intel\include `
    -IC:\Repo\triton-xpu\third_party\intel\lib `
    /DWIN32 /D_WINDOWS /EHsc -D__STDC_FORMAT_MACROS `
    /wd4244 /wd4624 /wd4715 /wd4530 `
    /Zi /RTC1 /bigobj /Zc:preprocessor /permissive- -std:c++17 -MD `
    /Fothird_party\intel\lib\TritonIntelGPUTransforms\CMakeFiles\TritonIntelGPUTransforms.dir\MyPass.cpp.obj `
    /Fdthird_party\intel\lib\TritonIntelGPUTransforms\CMakeFiles\TritonIntelGPUTransforms.dir\ `
    /FS -c C:\Repo\triton-xpu\third_party\intel\lib\TritonIntelGPUTransforms\MyPass.cpp

if ($LASTEXITCODE -ne 0) { throw "Compile failed" }

Write-Host "=== Linking libtriton.pyd ==="
link.exe /nologo @CMakeFiles\triton.rsp `
    /out:C:\Repo\triton-xpu\python\triton\_C\libtriton.pyd `
    /DLL /MACHINE:x64 /DEBUG /IMPLIB:triton.lib
if ($LASTEXITCODE -ne 0) { throw "Link libtriton failed" }

Write-Host "=== Linking triton-opt.exe ==="
link.exe /nologo @CMakeFiles\triton-opt.rsp `
    /out:bin\triton-opt.exe `
    /MACHINE:x64 /SUBSYSTEM:CONSOLE /DEBUG
if ($LASTEXITCODE -ne 0) { throw "Link triton-opt failed" }

Write-Host "=== Done ==="
