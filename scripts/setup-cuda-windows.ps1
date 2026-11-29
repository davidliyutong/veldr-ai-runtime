# Downloads and SHA-256 verifies the minimal NVIDIA CUDA 12.8.1 Toolkit
# components for Windows x64 builds on GitHub Actions.
param(
    [string]$InstallDir = "C:\cuda-12.8"
)

$ErrorActionPreference = 'Stop'
$BaseUrl = "https://developer.download.nvidia.com/compute/cuda/redist"

$Packages = @(
    @{ Path = "cuda_cudart/windows-x86_64/cuda_cudart-windows-x86_64-12.8.90-archive.zip"; Sha256 = "4a39058fd8519444a81cfc7ae055d136f48d1a31ffa41ae255b35b2edd61e13b" },
    @{ Path = "cuda_nvcc/windows-x86_64/cuda_nvcc-windows-x86_64-12.8.93-archive.zip"; Sha256 = "9fdc70b4271ed9aad4d64cd7076a7d96ec36512d074b9995fe638de669197391" },
    @{ Path = "cuda_nvrtc/windows-x86_64/cuda_nvrtc-windows-x86_64-12.8.93-archive.zip"; Sha256 = "a63302a077f0248a743a1a7caa7dbd80d0fac56c6cfa9c41fa05fac9b7e5eda5" },
    @{ Path = "libcublas/windows-x86_64/libcublas-windows-x86_64-12.8.4.1-archive.zip"; Sha256 = "57a470112cec7e112c95253dde8b3c7184d795dbd92b0bde77a4cb7f8c94c8aa" },
    @{ Path = "cuda_cccl/windows-x86_64/cuda_cccl-windows-x86_64-12.8.90-archive.zip"; Sha256 = "bd8548fa1ae82f92910bebc3079e14bd58c5a92aa64596d46bd610a478cb39d7" },
    @{ Path = "cuda_nvtx/windows-x86_64/cuda_nvtx-windows-x86_64-12.8.90-archive.zip"; Sha256 = "38dbd5941537fcb359137f26fe31b4e3528c504cc2a55fa10a9baaf0ff006187" },
    @{ Path = "cuda_profiler_api/windows-x86_64/cuda_profiler_api-windows-x86_64-12.8.90-archive.zip"; Sha256 = "0a9d628d2582bd58c78ba92827cd9613d62790924cde1178719f677fc03b6ee2" },
    @{ Path = "cuda_nvml_dev/windows-x86_64/cuda_nvml_dev-windows-x86_64-12.8.90-archive.zip"; Sha256 = "8504c77c1f28def5d66d7f1c71003bcf02083935c8d490e3538a1dda683222b7" }
)

$TmpDir = Join-Path $env:TEMP "cuda-12.8-setup-$PID"
New-Item -ItemType Directory -Force -Path $InstallDir, $TmpDir | Out-Null

try {
    foreach ($pkg in $Packages) {
        $name = Split-Path -Leaf $pkg.Path
        $zip = Join-Path $TmpDir $name
        $url = "$BaseUrl/$($pkg.Path)"
        Write-Host "==> Downloading $name"
        & curl.exe -fsSL --retry 3 --retry-delay 2 -o $zip $url
        if ($LASTEXITCODE -ne 0) { throw "Failed to download $url" }
        $got = (Get-FileHash -Algorithm SHA256 -Path $zip).Hash.ToLowerInvariant()
        if ($got -ne $pkg.Sha256) {
            throw "SHA-256 mismatch for ${name}: got $got, expected $($pkg.Sha256)"
        }
        $extractDir = Join-Path $TmpDir ($name -replace '\.zip$', '')
        New-Item -ItemType Directory -Force -Path $extractDir | Out-Null
        & python -c "import sys, zipfile; zipfile.ZipFile(sys.argv[1]).extractall(sys.argv[2])" $zip $extractDir
        if ($LASTEXITCODE -ne 0) { throw "Failed to unpack $zip" }
        $inner = Get-ChildItem -Path $extractDir -Directory | Select-Object -First 1
        $srcRoot = if ($inner) { $inner.FullName } else { $extractDir }
        & robocopy $srcRoot $InstallDir /E /NFL /NDL /NJH /NJS /NC /NS | Out-Null
        if ($LASTEXITCODE -gt 7) { throw "robocopy failed for $name (exit $LASTEXITCODE)" }
    }
} finally {
    Remove-Item -Recurse -Force $TmpDir -ErrorAction SilentlyContinue
}

if (-not (Test-Path "$InstallDir\bin\nvcc.exe")) {
    throw "nvcc.exe not found under $InstallDir\bin after installation"
}
foreach ($req in @(
    "lib\x64\cudart.lib",
    "lib\x64\cublas.lib",
    "lib\x64\cublasLt.lib",
    "bin\cudart64_12.dll",
    "bin\cublas64_12.dll",
    "bin\cublasLt64_12.dll"
)) {
    if (-not (Test-Path (Join-Path $InstallDir $req))) {
        throw "Required CUDA 12.8 file missing after installation: $req"
    }
}

& "$InstallDir\bin\nvcc.exe" --version
if ($env:GITHUB_PATH) {
    "$InstallDir\bin" | Out-File -FilePath $env:GITHUB_PATH -Encoding utf8 -Append
}
if ($env:GITHUB_ENV) {
    "CUDA_PATH=$InstallDir" | Out-File -FilePath $env:GITHUB_ENV -Encoding utf8 -Append
    "CUDAToolkit_ROOT=$InstallDir" | Out-File -FilePath $env:GITHUB_ENV -Encoding utf8 -Append
}
Write-Host "==> CUDA 12.8.1 installed at $InstallDir"
