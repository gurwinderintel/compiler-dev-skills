# Template: cross-Python-ABI rebuild.
# CMake is configured for Python 3.13; runtime venv (winxpu) uses 3.14.
# Recompiles only the pybind11-using files against 3.14 headers, plus any
# new pass .cpp, then links a .pyd that loads in 3.14.
#
# Adjust:
#   - $newCpp: list of new pass .cpp files to compile
#   - $py314Lib: where you copied python314.lib
#   - The "DecomposeFMADots.cpp.obj" anchor in the rsp regex if your new
#     pass goes elsewhere alphabetically

$ErrorActionPreference = "Stop"

$buildDir = "C:\Repo\triton-xpu\build\cmake.win-amd64-cpython-3.13"
$py314Inc = "C:\Program Files\Python314\Include"
$py314Lib = "$buildDir\python314.lib"  # copied from C:\Program Files\Python314\libs\python314.lib
$pybind11 = "C:\Repo\triton-xpu\.venv\Lib\site-packages\pybind11\include"

$vsPath = "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
$envOutput = cmd /c "`"$vsPath`" >nul 2>&1 && set" 2>&1
foreach ($line in $envOutput) {
    if ($line -match "^([^=]+)=(.*)$") {
        [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], "Process")
    }
}

Set-Location $buildDir

# Common include set for all compiles
$commonIncludes = @(
    "-IC:\Repo\triton-xpu\build\cmake.win-amd64-cpython-3.13\third_party\intel\lib\TritonIntelGPUTransforms",
    "-IC:\Repo\triton-xpu\third_party\intel\lib\TritonIntelGPUTransforms",
    "-IC:\Repo\triton-xpu\build\cmake.win-amd64-cpython-3.13\third_party\intel",
    "-IC:\Repo\triton-xpu\third_party\intel",
    "-IC:\Repo\triton-xpu\include",
    "-IC:\Repo\triton-xpu\.",
    "-IC:\Users\gurwinde\.triton\llvm\llvm-62b7cf96-windows-x64-2\include",
    "-IC:\Repo\triton-xpu\build\cmake.win-amd64-cpython-3.13\include",
    "-IC:\Repo\triton-xpu\third_party",
    "-IC:\Repo\triton-xpu\build\cmake.win-amd64-cpython-3.13\third_party",
    "-IC:\Repo\triton-xpu\python\src",
    "-IC:\Repo\triton-xpu\third_party\intel\include",
    "-IC:\Repo\triton-xpu\build\cmake.win-amd64-cpython-3.13\third_party\intel\include",
    "-IC:\Repo\triton-xpu\third_party\intel\lib"
)

$commonFlags = @(
    "/DWIN32", "/D_WINDOWS", "/EHsc", "-D__STDC_FORMAT_MACROS",
    "/wd4244", "/wd4624", "/wd4715", "/wd4530",
    "/Zi", "/RTC1", "/bigobj", "/Zc:preprocessor", "/permissive-", "-std:c++17", "-MD"
)

# 1. Compile any new pass .cpp (3.13 ABI is fine, no pybind11 here)
$newCpp = @(
    @{ src = "C:\Repo\triton-xpu\third_party\intel\lib\TritonIntelGPUTransforms\MyNewPass.cpp"
       obj = "third_party\intel\lib\TritonIntelGPUTransforms\CMakeFiles\TritonIntelGPUTransforms.dir\MyNewPass.cpp.obj" }
)
foreach ($c in $newCpp) {
    Write-Host "=== Compiling $($c.src) ==="
    $args = @("/nologo", "/TP") + $commonIncludes + $commonFlags + @(
        "/Fo$($c.obj)", "/FS", "-c", $c.src
    )
    & cl.exe @args
    if ($LASTEXITCODE -ne 0) { throw "Compile failed: $($c.src)" }
}

# 2. Recompile triton_xpu.cc against Python 3.14 headers (CRITICAL: -DPy_NO_LINK_LIB)
Write-Host "=== Compiling triton_xpu.cc against Python 3.14 ==="
$xpuArgs = @("/nologo", "/TP", "-DPy_NO_LINK_LIB") + $commonIncludes + @(
    "-I$py314Inc", "-I$pybind11"
) + $commonFlags + @(
    "/Fothird_party\intel\CMakeFiles\TritonXPU.dir\triton_xpu_py314.cc.obj",
    "/Fdthird_party\intel\CMakeFiles\TritonXPU.dir\triton_xpu_py314.pdb",
    "/FS", "-c", "C:\Repo\triton-xpu\third_party\intel\triton_xpu.cc"
)
& cl.exe @xpuArgs
if ($LASTEXITCODE -ne 0) { throw "triton_xpu.cc compile failed" }

# 3. Recompile main.cc (the file with PYBIND11_MODULE) against 3.14
Write-Host "=== Compiling main.cc against Python 3.14 ==="
$mainIncludes = @(
    "-IC:\Repo\triton-xpu\build\cmake.win-amd64-cpython-3.13",
    "-IC:\Repo\triton-xpu\include", "-IC:\Repo\triton-xpu\.",
    "-IC:\Users\gurwinde\.triton\llvm\llvm-62b7cf96-windows-x64-2\include",
    "-IC:\Repo\triton-xpu\build\cmake.win-amd64-cpython-3.13\include",
    "-IC:\Repo\triton-xpu\third_party",
    "-IC:\Repo\triton-xpu\build\cmake.win-amd64-cpython-3.13\third_party",
    "-IC:\Repo\triton-xpu\python\src", "-IC:\Repo\triton-xpu\third_party\intel\include",
    "-IC:\Repo\triton-xpu\build\cmake.win-amd64-cpython-3.13\third_party\intel\include",
    "-IC:\Repo\triton-xpu\third_party\intel\lib",
    "-IC:\Repo\triton-xpu\build\cmake.win-amd64-cpython-3.13\third_party\intel",
    "-IC:\Repo\triton-xpu\third_party\intel",
    "-IC:\Repo\triton-xpu\build\cmake.win-amd64-cpython-3.13\third_party\amd\lib\TritonAMDGPUTransforms\..\..\..\include",
    "-IC:\Repo\triton-xpu\third_party\amd\include",
    "-I$py314Inc", "-I$pybind11"
)
$mainArgs = @("/nologo", "/TP", "-DPy_NO_LINK_LIB", "-DTRITON_BACKENDS_TUPLE=(intel)") + $mainIncludes + $commonFlags + @(
    "/FoCMakeFiles\triton.dir\python\src\main_py314.cc.obj",
    "/FdCMakeFiles\triton.dir\python\src\main_py314.pdb",
    "/FS", "-c", "C:\Repo\triton-xpu\python\src\main.cc"
)
& cl.exe @mainArgs
if ($LASTEXITCODE -ne 0) { throw "main.cc compile failed" }

# 4. Build the 3.14 RSP
Write-Host "=== Preparing 3.14 RSP ==="
$rsp = Get-Content "CMakeFiles\triton.rsp" -Raw
$rsp = $rsp -replace 'third_party\\intel\\CMakeFiles\\TritonXPU.dir\\triton_xpu.cc.obj', 'third_party\intel\CMakeFiles\TritonXPU.dir\triton_xpu_py314.cc.obj'
$rsp = $rsp -replace 'CMakeFiles\\triton\.dir\\python\\src\\main\.cc\.obj', 'CMakeFiles\triton.dir\python\src\main_py314.cc.obj'
$rsp = $rsp -replace [regex]::Escape('C:\Users\gurwinde\AppData\Local\Programs\Python\Python313\libs\python313.lib'), $py314Lib
# Splice each new pass .obj after a stable anchor (DecomposeFMADots is alphabetically near most new passes)
foreach ($c in $newCpp) {
    $relObj = $c.obj -replace '\\', '\\'
    $rsp = $rsp -replace '(DecomposeFMADots\.cpp\.obj)', "`$1`n$($c.obj)"
}
Set-Content "CMakeFiles\triton_py314.rsp" $rsp

# 5. Link the .pyd
Write-Host "=== Linking libtriton_py314.pyd ==="
link.exe /nologo @CMakeFiles\triton_py314.rsp `
    /NODEFAULTLIB:python313.lib python314.lib `
    /out:C:\Repo\triton-xpu\libtriton_py314.pyd `
    /DLL /MACHINE:x64 /DEBUG /IMPLIB:triton_py314.lib
if ($LASTEXITCODE -ne 0) { throw "Link failed" }

Write-Host "=== Done: C:\Repo\triton-xpu\libtriton_py314.pyd ==="
