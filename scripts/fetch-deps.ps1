# Fetches and verifies all pinned upstream dependencies on Windows x64.
$ErrorActionPreference = 'Stop'
$Root = Split-Path -Parent $PSScriptRoot
Set-Location $Root

$Deps = @{}
foreach ($line in Get-Content "deps.env") {
    $trim = $line.Trim()
    if (-not $trim -or $trim.StartsWith("#")) { continue }
    $idx = $trim.IndexOf("=")
    if ($idx -gt 0) {
        $k = $trim.Substring(0, $idx).Trim()
        $v = $trim.Substring($idx + 1).Trim()
        $Deps[$k] = $v
    }
}

function Get-FileSha256([string]$Path) {
    return (Get-FileHash -Algorithm SHA256 -Path $Path).Hash.ToLowerInvariant()
}

function Fetch-Verified([string]$Url, [string]$Dest, [string]$WantSha) {
    $dir = Split-Path -Parent $Dest
    if ($dir -and -not (Test-Path $dir)) { New-Item -ItemType Directory -Force -Path $dir | Out-Null }
    if (Test-Path $Dest) {
        if ((Get-FileSha256 $Dest) -eq $WantSha.ToLowerInvariant()) { return }
        Remove-Item -Force $Dest
    }
    Write-Host "==> Downloading $(Split-Path -Leaf $Dest)"
    $tmp = "$Dest.tmp.$PID"
    & curl.exe -fsSL --retry 3 --retry-delay 2 -o $tmp $Url
    if ($LASTEXITCODE -ne 0) { throw "Failed to download $Url" }
    $got = Get-FileSha256 $tmp
    if ($got -ne $WantSha.ToLowerInvariant()) {
        Remove-Item -Force $tmp
        throw "SHA-256 mismatch for ${Url}: got $got, expected $WantSha"
    }
    Move-Item -Force $tmp $Dest
}

New-Item -ItemType Directory -Force -Path ".cache", "third_party" | Out-Null

# 1. llama.cpp (pinned commit)
$LlamaDir = "third_party\llama.cpp"
if (Test-Path "$LlamaDir\.git") {
    $cur = (& git -C $LlamaDir rev-parse HEAD 2>$null)
    if ($cur -ne $Deps["LLAMA_CPP_COMMIT"]) {
        Remove-Item -Recurse -Force $LlamaDir
    }
}
if (-not (Test-Path "$LlamaDir\.git")) {
    Write-Host "==> Cloning llama.cpp $($Deps['LLAMA_CPP_TAG']) ($($Deps['LLAMA_CPP_COMMIT']))"
    & git clone --depth 1 --branch $Deps["LLAMA_CPP_TAG"] $Deps["LLAMA_CPP_REPO"] $LlamaDir
    if ($LASTEXITCODE -ne 0) { throw "git clone llama.cpp failed" }
    $gotCommit = (& git -C $LlamaDir rev-parse HEAD).Trim()
    if ($gotCommit -ne $Deps["LLAMA_CPP_COMMIT"]) {
        Remove-Item -Recurse -Force $LlamaDir
        throw "llama.cpp commit mismatch: got $gotCommit, expected $($Deps['LLAMA_CPP_COMMIT'])"
    }
}

# 2. nlohmann/json single header
$JsonFile = ".cache\json-$($Deps['NLOHMANN_JSON_VERSION']).hpp"
Fetch-Verified $Deps["NLOHMANN_JSON_URL"] $JsonFile $Deps["NLOHMANN_JSON_SHA256"]
New-Item -ItemType Directory -Force -Path "third_party\nlohmann\include\nlohmann" | Out-Null
Copy-Item -Force $JsonFile "third_party\nlohmann\include\nlohmann\json.hpp"

# 3. sherpa-onnx C API header + Windows x64 shared libs
$CApiFile = ".cache\sherpa-c-api-$($Deps['SHERPA_ONNX_VERSION']).h"
Fetch-Verified $Deps["SHERPA_ONNX_C_API_URL"] $CApiFile $Deps["SHERPA_ONNX_C_API_SHA256"]

$SherpaArchive = $Deps["SHERPA_WINDOWS_AMD64_ARCHIVE"]
$SherpaUrl = "https://github.com/k2-fsa/sherpa-onnx/releases/download/v$($Deps['SHERPA_ONNX_VERSION'])/$SherpaArchive"
$SherpaTar = ".cache\$SherpaArchive"
Fetch-Verified $SherpaUrl $SherpaTar $Deps["SHERPA_WINDOWS_AMD64_SHA256"]

$SherpaDst = "third_party\sherpa-onnx-windows-amd64"
if (Test-Path $SherpaDst) { Remove-Item -Recurse -Force $SherpaDst }
New-Item -ItemType Directory -Force -Path "$SherpaDst\include\sherpa-onnx\c-api", "$SherpaDst\lib" | Out-Null
Copy-Item -Force $CApiFile "$SherpaDst\include\sherpa-onnx\c-api\c-api.h"

$TmpUnpack = ".cache\sherpa-unpack-$PID"
if (Test-Path $TmpUnpack) { Remove-Item -Recurse -Force $TmpUnpack }
New-Item -ItemType Directory -Force -Path $TmpUnpack | Out-Null
try {
    & python -c "import sys, tarfile; tarfile.open(sys.argv[1], 'r:bz2').extractall(sys.argv[2])" $SherpaTar $TmpUnpack
    if ($LASTEXITCODE -ne 0) { throw "Failed to unpack $SherpaTar" }
    $libDir = Get-ChildItem -Path $TmpUnpack -Directory | Select-Object -First 1
    Copy-Item -Force "$($libDir.FullName)\lib\*" "$SherpaDst\lib\"
} finally {
    Remove-Item -Recurse -Force $TmpUnpack -ErrorAction SilentlyContinue
}

Write-Host "==> Dependencies verified for windows-amd64"
