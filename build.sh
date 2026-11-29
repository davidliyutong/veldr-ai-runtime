#!/usr/bin/env bash
# Builds, stages, verifies, and archives veldr-ai-runtime for macOS or Linux.
#
# Environment variables:
#   TARGET_PLATFORM   darwin-arm64 | darwin-amd64 | linux-amd64 | linux-arm64 (default: host)
#   ENABLE_CUDA       1 to build dynamic ggml-cuda backend on Linux (auto-detected if nvcc exists)
#   CUDA_ARCHS        CMake CUDA architectures (default: "61-virtual;75-virtual;80-virtual;86-real;89-real;90-virtual")
#   CCCL_VERSION      GGML_CUDA_CCCL_VERSION for CUDA 12.x (default: v3.4.3)
#   SKIP_SMOKE_TEST   1 to skip running smoke-test.py (e.g. cross-compile without Rosetta)
set -euo pipefail
cd "$(dirname "$0")"
source deps.env

detect_host() {
  local os arch
  case "$(uname -s)" in
    Darwin) os=darwin ;;
    Linux)  os=linux ;;
    *) echo "unsupported OS: $(uname -s)" >&2; exit 1 ;;
  esac
  case "$(uname -m)" in
    arm64|aarch64) arch=arm64 ;;
    x86_64|amd64)  arch=amd64 ;;
    *) echo "unsupported arch: $(uname -m)" >&2; exit 1 ;;
  esac
  echo "${os}-${arch}"
}

HOST_PLATFORM=$(detect_host)
PLATFORM="${TARGET_PLATFORM:-$HOST_PLATFORM}"

case "$PLATFORM" in
  darwin-arm64|darwin-amd64|linux-amd64|linux-arm64) ;;
  *) echo "unsupported TARGET_PLATFORM: $PLATFORM" >&2; exit 1 ;;
esac

echo "==> Fetching verified dependencies for $PLATFORM"
TARGET_PLATFORM="$PLATFORM" ./scripts/fetch-deps.sh

BUILD_DIR="build-${PLATFORM}"
STAGE_DIR="dist/stage/${PLATFORM}"
RELEASE_DIR="dist/release"
mkdir -p "$RELEASE_DIR"

CMAKE_ARGS=(
  -S .
  -B "$BUILD_DIR"
  -DCMAKE_BUILD_TYPE=Release
  "-DVELDR_LLAMA_DIR=${PWD}/third_party/llama.cpp"
  "-DVELDR_SHERPA_LIB_DIR=${PWD}/third_party/sherpa-onnx-${PLATFORM}/lib"
  "-DVELDR_SHERPA_INCLUDE_DIR=${PWD}/third_party/sherpa-onnx-${PLATFORM}/include"
  "-DVELDR_NLOHMANN_INCLUDE_DIR=${PWD}/third_party/nlohmann/include"
  "-DVELDR_AI_RUNTIME_ABI=${VELDR_AI_RUNTIME_ABI}"
  "-DVELDR_AI_RUNTIME_VERSION=${VELDR_AI_RUNTIME_VERSION}"
)

if command -v ninja >/dev/null 2>&1; then
  CMAKE_ARGS+=(-G Ninja)
fi

WITH_CUDA=0
if [[ "$PLATFORM" == darwin-* ]]; then
  OSX_ARCH=$([[ "$PLATFORM" == darwin-arm64 ]] && echo arm64 || echo x86_64)
  CMAKE_ARGS+=(
    "-DCMAKE_OSX_ARCHITECTURES=${OSX_ARCH}"
    "-DCMAKE_OSX_DEPLOYMENT_TARGET=13.3"
    "-DVELDR_ENABLE_METAL=ON"
  )
  # Portable x86_64 macOS CPU backend (AVX2/SSE4.2 variants via GGML_CPU_ALL_VARIANTS when x86_64)
  if [[ "$OSX_ARCH" == "x86_64" ]]; then
    CMAKE_ARGS+=(-DGGML_CPU_ALL_VARIANTS=OFF -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON)
  fi
else
  # Linux glibc
  if [[ "${ENABLE_CUDA:-}" == "1" ]] || [[ -z "${ENABLE_CUDA:-}" && -x /usr/local/cuda/bin/nvcc ]]; then
    WITH_CUDA=1
    CUDA_ARCHS="${CUDA_ARCHS:-61-virtual;75-virtual;80-virtual;86-real;89-real;90-virtual}"
    CMAKE_ARGS+=(
      -DVELDR_ENABLE_CUDA=ON
      "-DCMAKE_CUDA_ARCHITECTURES=${CUDA_ARCHS}"
      "-DGGML_CUDA_CCCL_VERSION=${CCCL_VERSION:-v3.4.3}"
    )
  else
    CMAKE_ARGS+=(-DVELDR_ENABLE_CUDA=OFF)
  fi
  if [[ "$PLATFORM" == linux-amd64 ]]; then
    CMAKE_ARGS+=(-DGGML_CPU_ALL_VARIANTS=ON)
  else
    # Portable ARMv8.2+dotprod+fp16 on linux-arm64
    CMAKE_ARGS+=(-DGGML_CPU_ALL_VARIANTS=OFF)
  fi
fi

echo "==> Configuring CMake for $PLATFORM (CUDA=$WITH_CUDA)"
cmake "${CMAKE_ARGS[@]}"

if [[ "$(uname -s)" == "Darwin" ]]; then
  JOBS=$(sysctl -n hw.logicalcpu)
else
  JOBS=$(nproc)
fi

echo "==> Building with $JOBS jobs"
cmake --build "$BUILD_DIR" --config Release -j "$JOBS"

echo "==> Staging self-contained bundle for $PLATFORM"
if [[ "$PLATFORM" == darwin-* ]]; then
  OSX_ARCH=$([[ "$PLATFORM" == darwin-arm64 ]] && echo arm64 || echo x86_64)
  ./scripts/package-macos.sh "$BUILD_DIR/bin" "third_party/sherpa-onnx-${PLATFORM}/lib" "$STAGE_DIR" "$OSX_ARCH"
else
  ./scripts/package-linux.sh "$BUILD_DIR/bin" "third_party/sherpa-onnx-${PLATFORM}/lib" "$STAGE_DIR" "$WITH_CUDA" "${CUDA_LIB_DIR:-/usr/local/cuda/lib64}"
fi

if [[ "${SKIP_SMOKE_TEST:-0}" != "1" ]]; then
  if [[ "$PLATFORM" == "$HOST_PLATFORM" ]]; then
    echo "==> Running protocol smoke tests on $STAGE_DIR"
    python3 scripts/smoke-test.py "$STAGE_DIR"
  elif [[ "$PLATFORM" == "darwin-amd64" && "$HOST_PLATFORM" == "darwin-arm64" ]] && arch -x86_64 /usr/bin/true 2>/dev/null; then
    echo "==> Running protocol smoke tests on $STAGE_DIR via Rosetta 2 (x86_64)"
    python3 scripts/smoke-test.py "$STAGE_DIR"
  else
    echo "==> Skipping execution smoke test for cross-compiled target $PLATFORM on host $HOST_PLATFORM"
  fi
fi

ARCHIVE="$RELEASE_DIR/veldr-ai-runtime-${PLATFORM}.tar.gz"
echo "==> Archiving flat tarball $ARCHIVE"
(cd "$STAGE_DIR" && LC_ALL=C tar -czf "$OLDPWD/$ARCHIVE" -- *)
ls -lh "$ARCHIVE"
