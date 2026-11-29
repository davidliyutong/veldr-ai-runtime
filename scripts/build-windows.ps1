# Builds, stages, smoke-tests, and zips veldr-ai-runtime for windows-amd64.
param(
    [switch]$EnableCuda,
    [string]$CudaArchs = "75-virtual;80-virtual;86-real;89-real",
    [string]$CcclVersion = "v3.4.3",
    [switch]$SkipSmokeTest
)

$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Deps = @{}
foreach ($line in Get-Content "deps.env") {
    $trim = $line.Trim()
    if (-not $trim -or $trim.StartsWith("#")) { continue }
    $idx = $trim.IndexOf("=")
    if ($idx -gt 0) {
        $Deps[$trim.Substring(0, $idx).Trim()] = $trim.Substring($idx + 1).Trim()
    }
}

Write-Host "==> Fetching verified dependencies for windows-amd64"
& "$PSScriptRoot\fetch-deps.ps1"

$WithCuda = $EnableCuda.IsPresent -or ([bool]$env:CUDA_PATH -and (Test-Path "$env:CUDA_PATH\bin\nvcc.exe"))
$BuildDir = "build-windows-amd64"
$StageDir = "dist\stage\windows-amd64"
$ReleaseDir = "dist\release"
New-Item -ItemType Directory -Force -Path $ReleaseDir | Out-Null

$ClCmd = Get-Command cl.exe -ErrorAction Stop
$ClPath = $ClCmd.Source.Replace('\', '/')
Write-Host "==> Using MSVC compiler: $ClPath"

$CmakeArgs = @(
    "-S", ".",
    "-B", $BuildDir,
    "-G", "Ninja",
    "-DCMAKE_C_COMPILER=$ClPath",
    "-DCMAKE_CXX_COMPILER=$ClPath",
    "-DCMAKE_BUILD_TYPE=Release",
    "-DVELDR_LLAMA_DIR=$Root\third_party\llama.cpp",
    "-DVELDR_SHERPA_LIB_DIR=$Root\third_party\sherpa-onnx-windows-amd64\lib",
    "-DVELDR_SHERPA_INCLUDE_DIR=$Root\third_party\sherpa-onnx-windows-amd64\include",
    "-DVELDR_NLOHMANN_INCLUDE_DIR=$Root\third_party\nlohmann\include",
    "-DVELDR_AI_RUNTIME_ABI=$($Deps['VELDR_AI_RUNTIME_ABI'])",
    "-DVELDR_AI_RUNTIME_VERSION=$($Deps['VELDR_AI_RUNTIME_VERSION'])",
    "-DGGML_CPU_ALL_VARIANTS=ON"
)

if ($WithCuda) {
    $CudaRoot = $env:CUDA_PATH.Replace('\', '/')
    $NvccPath = (Join-Path $env:CUDA_PATH "bin\nvcc.exe").Replace('\', '/')
    Write-Host "==> Using CUDA Toolkit: $CudaRoot ($NvccPath)"
    $CmakeArgs += @(
        "-DVELDR_ENABLE_CUDA=ON",
        "-DCUDAToolkit_ROOT=$CudaRoot",
        "-DCMAKE_CUDA_COMPILER=$NvccPath",
        "-DCMAKE_CUDA_ARCHITECTURES=$CudaArchs",
        "-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler",
        "-DGGML_CUDA_CCCL_VERSION=$CcclVersion"
    )
} else {
    $CmakeArgs += @("-DVELDR_ENABLE_CUDA=OFF")
}

Write-Host "==> Configuring CMake for windows-amd64 (CUDA=$WithCuda)"
& cmake @CmakeArgs
if ($LASTEXITCODE -ne 0) { throw "CMake configure failed" }

$Jobs = [Math]::Max(1, [Environment]::ProcessorCount)
Write-Host "==> Building with $Jobs jobs"
& cmake --build $BuildDir --config Release -j $Jobs
if ($LASTEXITCODE -ne 0) { throw "CMake build failed" }

Write-Host "==> Staging self-contained bundle in $StageDir"
if (Test-Path $StageDir) { Remove-Item -Recurse -Force $StageDir }
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

$BinDir = "$BuildDir\bin"
Copy-Item -Force "$BinDir\veldr-llama-worker.exe" "$StageDir\"
Copy-Item -Force "$BinDir\veldr-speech-worker.exe" "$StageDir\"
Copy-Item -Force "$BinDir\*.dll" "$StageDir\"

# Copy sherpa-onnx C API + ONNX Runtime DLLs
$SherpaLib = "third_party\sherpa-onnx-windows-amd64\lib"
foreach ($dll in @("sherpa-onnx-c-api.dll", "onnxruntime.dll", "onnxruntime_providers_shared.dll")) {
    $src = Join-Path $SherpaLib $dll
    if (Test-Path $src) { Copy-Item -Force $src "$StageDir\" }
}

# Copy minimal CUDA redistributable DLLs when CUDA backend is enabled
if ($WithCuda) {
    if (-not (Test-Path "$StageDir\ggml-cuda.dll")) {
        throw "WithCuda enabled but ggml-cuda.dll was not produced in $BinDir"
    }
    $cudaSearchDirs = @("$env:CUDA_PATH\bin", "$env:CUDA_PATH\bin\x64", "$env:CUDA_PATH\lib") | Where-Object { $_ -and (Test-Path $_) }
    foreach ($pattern in @("cudart64_*.dll", "cublas64_*.dll", "cublasLt64_*.dll")) {
        $copied = $false
        foreach ($d in $cudaSearchDirs) {
            $matches = Get-ChildItem -Path $d -Filter $pattern -File -ErrorAction SilentlyContinue
            foreach ($m in $matches) {
                Copy-Item -Force $m.FullName "$StageDir\"
                $copied = $true
            }
            if ($copied) { break }
        }
        if (-not $copied) {
            throw "Missing CUDA redistributable matching $pattern under $env:CUDA_PATH"
        }
    }
}

Copy-Item -Force "LICENSE" "$StageDir\LICENSE"
Copy-Item -Force "THIRD_PARTY_NOTICES.txt" "$StageDir\THIRD_PARTY_NOTICES.txt"

Write-Host "==> Staged files in ${StageDir}:"
Get-ChildItem $StageDir | Format-Table Name, Length -AutoSize

if (-not $SkipSmokeTest) {
    Write-Host "==> Running protocol smoke tests on $StageDir"
    & python scripts\smoke-test.py $StageDir
    if ($LASTEXITCODE -ne 0) { throw "Smoke test failed" }
}

$ZipPath = Join-Path $Root "$ReleaseDir\veldr-ai-runtime-windows-amd64.zip"
if (Test-Path $ZipPath) { Remove-Item -Force $ZipPath }
Write-Host "==> Creating flat zip archive $ZipPath"
# Use Python zipfile to guarantee clean POSIX-compatible flat zip paths with no wrapper folder
& python -c "
import os, sys, zipfile
src = sys.argv[1]
dst = sys.argv[2]
with zipfile.ZipFile(dst, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
    for name in sorted(os.listdir(src)):
        full = os.path.join(src, name)
        if os.path.isfile(full):
            zf.write(full, arcname=name)
" $StageDir $ZipPath
if ($LASTEXITCODE -ne 0) { throw "Zip creation failed" }
Get-Item $ZipPath | Format-Table Name, Length
