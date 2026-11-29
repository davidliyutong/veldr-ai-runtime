#!/usr/bin/env bash
# Stages a self-contained flat Linux glibc runtime directory with $ORIGIN RUNPATHs,
# including dynamic ggml-cuda + minimal CUDA 12 runtime shared libraries when enabled.
set -euo pipefail

BUILD_BIN="$1"
SHERPA_LIB="$2"
STAGE_DIR="$3"
WITH_CUDA="${4:-0}"
CUDA_LIB_DIR="${5:-/usr/local/cuda/lib64}"

rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR"

cp "$BUILD_BIN/veldr-llama-worker" "$STAGE_DIR/veldr-llama-worker"
cp "$BUILD_BIN/veldr-speech-worker" "$STAGE_DIR/veldr-speech-worker"
chmod 755 "$STAGE_DIR/veldr-llama-worker" "$STAGE_DIR/veldr-speech-worker"

# Copy exact DT_NEEDED shared libs produced by our build (libllama.so.0, libggml.so.0, libggml-base.so.0)
copy_needed_elf() {
  local target="$1"
  local dep
  for dep in $(readelf -d "$target" | sed -n 's/.*(NEEDED).*Shared library: \[\(.*\)\]/\1/p'); do
    if [[ -e "$BUILD_BIN/$dep" && ! -e "$STAGE_DIR/$dep" ]]; then
      cp -L "$BUILD_BIN/$dep" "$STAGE_DIR/$dep"
      chmod 644 "$STAGE_DIR/$dep"
      copy_needed_elf "$STAGE_DIR/$dep"
    fi
  done
}

copy_needed_elf "$STAGE_DIR/veldr-llama-worker"

# Copy all dynamic ggml backend plugins (libggml-cpu*.so, libggml-cuda*.so, etc.)
for f in "$BUILD_BIN"/libggml-*.so; do
  [[ -e "$f" ]] || continue
  base=$(basename "$f")
  case "$base" in
    libggml-base.so*) continue ;;
  esac
  if [[ -L "$f" ]]; then
    continue
  fi
  cp -L "$f" "$STAGE_DIR/$base"
  chmod 644 "$STAGE_DIR/$base"
  copy_needed_elf "$STAGE_DIR/$base"
done

# Copy sherpa-onnx C API + ONNX Runtime .so
cp -L "$SHERPA_LIB/libsherpa-onnx-c-api.so" "$STAGE_DIR/libsherpa-onnx-c-api.so"
cp -L "$SHERPA_LIB/libonnxruntime.so" "$STAGE_DIR/libonnxruntime.so"
chmod 644 "$STAGE_DIR/libsherpa-onnx-c-api.so" "$STAGE_DIR/libonnxruntime.so"

# When built with CUDA, bundle minimal NVIDIA CUDA redistributable runtime libs
# (libcudart, libcublas, libcublasLt) dereferenced to their SONAMEs.
# libcuda.so.1 is the host NVIDIA driver and is NEVER bundled.
if [[ "$WITH_CUDA" == "1" ]]; then
  if [[ ! -f "$STAGE_DIR/libggml-cuda.so" ]]; then
    echo "ERROR: WITH_CUDA=1 but libggml-cuda.so was not built in $BUILD_BIN" >&2
    exit 1
  fi
  for dep in $(readelf -d "$STAGE_DIR/libggml-cuda.so" | sed -n 's/.*(NEEDED).*Shared library: \[\(.*\)\]/\1/p'); do
    case "$dep" in
      libcudart.so.*|libcublas.so.*|libcublasLt.so.*)
        if [[ -e "$CUDA_LIB_DIR/$dep" ]]; then
          cp -L "$CUDA_LIB_DIR/$dep" "$STAGE_DIR/$dep"
          chmod 644 "$STAGE_DIR/$dep"
        else
          echo "ERROR: missing CUDA redistributable $dep in $CUDA_LIB_DIR" >&2
          exit 1
        fi
        ;;
    esac
  done
  # Also pull transitive CUDA deps (libcublas.so.12 -> libcublasLt.so.12)
  for f in "$STAGE_DIR"/libcublas.so.*; do
    [[ -e "$f" ]] || continue
    for dep in $(readelf -d "$f" | sed -n 's/.*(NEEDED).*Shared library: \[\(.*\)\]/\1/p'); do
      case "$dep" in
        libcudart.so.*|libcublas.so.*|libcublasLt.so.*)
          if [[ ! -e "$STAGE_DIR/$dep" && -e "$CUDA_LIB_DIR/$dep" ]]; then
            cp -L "$CUDA_LIB_DIR/$dep" "$STAGE_DIR/$dep"
            chmod 644 "$STAGE_DIR/$dep"
          fi
          ;;
      esac
    done
  done
fi

cp LICENSE "$STAGE_DIR/LICENSE"
cp THIRD_PARTY_NOTICES.txt "$STAGE_DIR/THIRD_PARTY_NOTICES.txt"

# Ensure non-transitive DT_RUNPATH='$ORIGIN' is set on executables and shared libs
# that depend on other bundled libraries (skipping libcublasLt which has only system deps).
if command -v patchelf >/dev/null 2>&1; then
  for f in "$STAGE_DIR/veldr-llama-worker" "$STAGE_DIR/veldr-speech-worker" "$STAGE_DIR"/*.so "$STAGE_DIR"/*.so.*; do
    [[ -f "$f" ]] || continue
    case "$(basename "$f")" in
      libcublasLt.so.*) continue ;;
    esac
    patchelf --set-rpath '$ORIGIN' "$f"
  done
fi

echo "==> Verifying Linux ELF RUNPATHs and dependencies"
for f in "$STAGE_DIR/veldr-llama-worker" "$STAGE_DIR/veldr-speech-worker"; do
  readelf -d "$f" | grep -E 'RPATH|RUNPATH' | grep -q '\$ORIGIN' || {
    echo "ERROR: $f missing \$ORIGIN RPATH/RUNPATH" >&2
    exit 1
  }
  if ldd "$f" | grep -q 'not found'; then
    echo "ERROR: unresolved dependency in $f:" >&2
    ldd "$f" >&2
    exit 1
  fi
done

echo "==> Staged files in $STAGE_DIR:"
ls -lh "$STAGE_DIR"
