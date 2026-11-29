#!/usr/bin/env bash
# Fetches and cryptographically verifies all pinned upstream dependencies
# (llama.cpp commit, nlohmann/json.hpp, sherpa-onnx c-api.h + platform shared libs).
set -euo pipefail
cd "$(dirname "$0")/.."
source deps.env

detect_platform() {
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

PLATFORM="${TARGET_PLATFORM:-$(detect_platform)}"
case "$PLATFORM" in
  darwin-arm64)
    SHERPA_ARCHIVE="$SHERPA_DARWIN_ARM64_ARCHIVE"
    SHERPA_SHA256="$SHERPA_DARWIN_ARM64_SHA256"
    ;;
  darwin-amd64)
    SHERPA_ARCHIVE="$SHERPA_DARWIN_AMD64_ARCHIVE"
    SHERPA_SHA256="$SHERPA_DARWIN_AMD64_SHA256"
    ;;
  linux-amd64)
    SHERPA_ARCHIVE="$SHERPA_LINUX_AMD64_ARCHIVE"
    SHERPA_SHA256="$SHERPA_LINUX_AMD64_SHA256"
    ;;
  linux-arm64)
    SHERPA_ARCHIVE="$SHERPA_LINUX_ARM64_ARCHIVE"
    SHERPA_SHA256="$SHERPA_LINUX_ARM64_SHA256"
    ;;
  *)
    echo "unsupported TARGET_PLATFORM for POSIX fetch-deps.sh: $PLATFORM" >&2
    exit 1
    ;;
esac

sha256_file() {
  if command -v sha256sum >/dev/null 2>&1; then
    sha256sum "$1" | awk '{print $1}'
  else
    shasum -a 256 "$1" | awk '{print $1}'
  fi
}

fetch_verified() {
  local url="$1" dest="$2" want="$3"
  mkdir -p "$(dirname "$dest")"
  if [[ -f "$dest" ]]; then
    local got
    got=$(sha256_file "$dest")
    if [[ "$got" == "$want" ]]; then
      return 0
    fi
    rm -f "$dest"
  fi
  echo "==> Downloading $(basename "$dest")"
  local tmp="${dest}.tmp.$$"
  curl -fsSL --retry 3 --retry-delay 2 -o "$tmp" "$url"
  local got
  got=$(sha256_file "$tmp")
  if [[ "$got" != "$want" ]]; then
    rm -f "$tmp"
    echo "SHA-256 mismatch for $url: got $got, expected $want" >&2
    exit 1
  fi
  mv -f "$tmp" "$dest"
}

CACHE_DIR=".cache"
mkdir -p "$CACHE_DIR" third_party

# 1. llama.cpp (pinned commit)
LLAMA_DIR="third_party/llama.cpp"
if [[ -d "$LLAMA_DIR/.git" ]]; then
  cur=$(git -C "$LLAMA_DIR" rev-parse HEAD 2>/dev/null || true)
  if [[ "$cur" != "$LLAMA_CPP_COMMIT" ]]; then
    rm -rf "$LLAMA_DIR"
  fi
fi
if [[ ! -d "$LLAMA_DIR/.git" ]]; then
  echo "==> Cloning llama.cpp $LLAMA_CPP_TAG ($LLAMA_CPP_COMMIT)"
  git clone --depth 1 --branch "$LLAMA_CPP_TAG" "$LLAMA_CPP_REPO" "$LLAMA_DIR"
  got_commit=$(git -C "$LLAMA_DIR" rev-parse HEAD)
  if [[ "$got_commit" != "$LLAMA_CPP_COMMIT" ]]; then
    rm -rf "$LLAMA_DIR"
    echo "llama.cpp tag $LLAMA_CPP_TAG commit mismatch: got $got_commit, expected $LLAMA_CPP_COMMIT" >&2
    exit 1
  fi
fi

# 2. nlohmann/json single header
fetch_verified "$NLOHMANN_JSON_URL" "$CACHE_DIR/json-${NLOHMANN_JSON_VERSION}.hpp" "$NLOHMANN_JSON_SHA256"
mkdir -p third_party/nlohmann/include/nlohmann
cp "$CACHE_DIR/json-${NLOHMANN_JSON_VERSION}.hpp" third_party/nlohmann/include/nlohmann/json.hpp

# 3. sherpa-onnx C API header + target platform prebuilt shared libs
fetch_verified "$SHERPA_ONNX_C_API_URL" "$CACHE_DIR/sherpa-c-api-${SHERPA_ONNX_VERSION}.h" "$SHERPA_ONNX_C_API_SHA256"
SHERPA_URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/v${SHERPA_ONNX_VERSION}/${SHERPA_ARCHIVE}"
fetch_verified "$SHERPA_URL" "$CACHE_DIR/$SHERPA_ARCHIVE" "$SHERPA_SHA256"

SHERPA_DST="third_party/sherpa-onnx-${PLATFORM}"
rm -rf "$SHERPA_DST"
mkdir -p "$SHERPA_DST/include/sherpa-onnx/c-api" "$SHERPA_DST/lib"
cp "$CACHE_DIR/sherpa-c-api-${SHERPA_ONNX_VERSION}.h" "$SHERPA_DST/include/sherpa-onnx/c-api/c-api.h"

tmp_unpack=$(mktemp -d)
trap 'rm -rf "$tmp_unpack"' EXIT
tar -xjf "$CACHE_DIR/$SHERPA_ARCHIVE" -C "$tmp_unpack"
cp -R "$tmp_unpack"/*/lib/* "$SHERPA_DST/lib/"

echo "==> Dependencies verified for $PLATFORM"
