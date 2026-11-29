#!/usr/bin/env bash
# Stages a self-contained flat macOS runtime directory with @loader_path RPATHs,
# verifies otool -L has only system frameworks/libs and @loader_path entries,
# and ad-hoc signs every Mach-O binary and dylib.
set -euo pipefail

BUILD_BIN="$1"
SHERPA_LIB="$2"
STAGE_DIR="$3"
EXPECTED_ARCH="$4" # arm64 or x86_64

rm -rf "$STAGE_DIR"
mkdir -p "$STAGE_DIR"

cp "$BUILD_BIN/veldr-llama-worker" "$STAGE_DIR/veldr-llama-worker"
cp "$BUILD_BIN/veldr-speech-worker" "$STAGE_DIR/veldr-speech-worker"
chmod 755 "$STAGE_DIR/veldr-llama-worker" "$STAGE_DIR/veldr-speech-worker"

# Copy runtime shared libraries from build output (dereferencing SONAME symlinks so
# each library exists once under the exact filename expected by Mach-O load commands
# and ggml_backend_load_all_from_path).
copy_needed_from_build() {
  local f base
  # 1. Exact SONAME dylibs referenced by veldr-llama-worker (libllama.*.dylib, libggml.*.dylib, libggml-base.*.dylib)
  for dep in $(otool -L "$BUILD_BIN/veldr-llama-worker" | tail -n +2 | awk '{print $1}'); do
    base=$(basename "$dep")
    if [[ -e "$BUILD_BIN/$base" && ! -e "$STAGE_DIR/$base" ]]; then
      cp -L "$BUILD_BIN/$base" "$STAGE_DIR/$base"
      chmod 644 "$STAGE_DIR/$base"
    fi
  done
  # 2. Transitive deps of already-copied dylibs (e.g. libggml-base.0.dylib)
  local changed=1
  while [[ $changed -eq 1 ]]; do
    changed=0
    for f in "$STAGE_DIR"/*.dylib; do
      [[ -e "$f" ]] || continue
      for dep in $(otool -L "$f" | tail -n +2 | awk '{print $1}'); do
        base=$(basename "$dep")
        if [[ -e "$BUILD_BIN/$base" && ! -e "$STAGE_DIR/$base" ]]; then
          cp -L "$BUILD_BIN/$base" "$STAGE_DIR/$base"
          chmod 644 "$STAGE_DIR/$base"
          changed=1
        fi
      done
    done
  done
  # 3. Dynamic ggml backend plugins (CMake MODULE targets produce .so on macOS;
  # also check .dylib in case any backend is built as SHARED)
  for f in "$BUILD_BIN"/libggml-*.so "$BUILD_BIN"/libggml-*.dylib; do
    [[ -e "$f" ]] || continue
    base=$(basename "$f")
    # Skip libggml-base* (already copied under its SONAME above) and symlinks
    case "$base" in
      libggml-base*) continue ;;
    esac
    if [[ -L "$f" ]]; then
      continue
    fi
    cp -L "$f" "$STAGE_DIR/$base"
    chmod 644 "$STAGE_DIR/$base"
    # Copy any transitive ggml/llama deps referenced by the plugin
    for dep in $(otool -L "$STAGE_DIR/$base" | tail -n +2 | awk '{print $1}'); do
      local dbase
      dbase=$(basename "$dep")
      if [[ -e "$BUILD_BIN/$dbase" && ! -e "$STAGE_DIR/$dbase" ]]; then
        cp -L "$BUILD_BIN/$dbase" "$STAGE_DIR/$dbase"
        chmod 644 "$STAGE_DIR/$dbase"
      fi
    done
  done
}

copy_needed_from_build

# Copy sherpa-onnx C API + ONNX Runtime dylibs
cp -L "$SHERPA_LIB/libsherpa-onnx-c-api.dylib" "$STAGE_DIR/libsherpa-onnx-c-api.dylib"
cp -L "$SHERPA_LIB/libonnxruntime.dylib" "$STAGE_DIR/libonnxruntime.dylib"
chmod 644 "$STAGE_DIR/libsherpa-onnx-c-api.dylib" "$STAGE_DIR/libonnxruntime.dylib"

# Copy license notices
cp LICENSE "$STAGE_DIR/LICENSE"
cp THIRD_PARTY_NOTICES.txt "$STAGE_DIR/THIRD_PARTY_NOTICES.txt"

# Rewrite all non-system dylib IDs and dependencies to @loader_path/<basename>,
# keep LC_RPATH=@loader_path, and re-sign ad-hoc.
rewrite_macho() {
  local target="$1"
  local is_dylib="$2"
  chmod u+w "$target"

  if [[ "$is_dylib" == "1" ]]; then
    local base
    base=$(basename "$target")
    install_name_tool -id "@loader_path/$base" "$target"
  fi

  # Remove any absolute/build-dir LC_RPATHs, ensure @loader_path exists
  local rpaths has_loader=0
  rpaths=$(otool -l "$target" | awk '/cmd LC_RPATH/{f=1} f && /path /{print $2; f=0}')
  for rp in $rpaths; do
    if [[ "$rp" == "@loader_path" ]]; then
      has_loader=1
    else
      install_name_tool -delete_rpath "$rp" "$target" 2>/dev/null || true
    fi
  done
  if [[ "$has_loader" -eq 0 ]]; then
    install_name_tool -add_rpath "@loader_path" "$target" 2>/dev/null || true
  fi

  local dep base
  for dep in $(otool -L "$target" | tail -n +2 | awk '{print $1}'); do
    case "$dep" in
      /System/Library/*|/usr/lib/*) continue ;;
    esac
    base=$(basename "$dep")
    if [[ -f "$STAGE_DIR/$base" ]]; then
      if [[ "$dep" != "@loader_path/$base" ]]; then
        install_name_tool -change "$dep" "@loader_path/$base" "$target"
      fi
    else
      echo "ERROR: $target references non-system library not bundled in stage dir: $dep" >&2
      exit 1
    fi
  done

  codesign --force --sign - "$target" >/dev/null 2>&1
}

for f in "$STAGE_DIR"/*.dylib; do
  [[ -e "$f" ]] || continue
  rewrite_macho "$f" 1
done
for f in "$STAGE_DIR"/*.so; do
  [[ -e "$f" ]] || continue
  rewrite_macho "$f" 0
done
rewrite_macho "$STAGE_DIR/veldr-llama-worker" 0
rewrite_macho "$STAGE_DIR/veldr-speech-worker" 0

# Strict verification: architecture + self-contained otool -L audit
echo "==> Verifying macOS Mach-O binaries and dylibs ($EXPECTED_ARCH)"
for f in "$STAGE_DIR/veldr-llama-worker" "$STAGE_DIR/veldr-speech-worker" "$STAGE_DIR"/*.dylib "$STAGE_DIR"/*.so; do
  [[ -e "$f" ]] || continue
  local_arch=$(lipo -archs "$f")
  if [[ "$local_arch" != *"$EXPECTED_ARCH"* ]]; then
    echo "ERROR: $f has arch '$local_arch', expected '$EXPECTED_ARCH'" >&2
    exit 1
  fi
  for dep in $(otool -L "$f" | tail -n +2 | awk '{print $1}'); do
    case "$dep" in
      /System/Library/*|/usr/lib/*|@loader_path/*) ;;
      *)
        echo "ERROR: non-portable dependency in $(basename "$f"): $dep" >&2
        exit 1
        ;;
    esac
  done
done

echo "==> Staged files in $STAGE_DIR:"
ls -lh "$STAGE_DIR"
