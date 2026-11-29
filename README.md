# veldr-ai-runtime

Self-contained native local AI stdio workers for the `veldr` Hub (macOS, Linux glibc, and Windows x64):

- **`veldr-llama-worker`**: Private newline-delimited JSON (`JSONL`) stdio worker built against pinned `llama.cpp` (`v1.1.0`), supporting Fill-in-the-Middle (`fim`, latest-only cancellation) and general text generation (`generate`, optional JSON Schema GBNF grammar) with Metal + CPU on macOS and dynamic CUDA + CPU on Linux glibc and Windows x64 (automatic CPU fallback when a GPU or driver is unavailable).
- **`veldr-speech-worker`**: Private 5-byte framed binary+JSON stdio worker built against pinned `sherpa-onnx` (`v2.0.3`), wrapping Silero VAD and SenseVoice Small INT8 for low-latency in-memory streaming dictation (`16 kHz` mono `Int16LE` PCM, zero disk audio persistence).

## Platforms

| Platform | Archive | Llama Backends | Speech Backend |
| --- | --- | --- | --- |
| `darwin-arm64` | `veldr-ai-runtime-darwin-arm64.tar.gz` | Metal + CPU | CPU (ONNX Runtime) |
| `darwin-amd64` | `veldr-ai-runtime-darwin-amd64.tar.gz` | Metal + CPU | CPU (ONNX Runtime) |
| `linux-amd64` | `veldr-ai-runtime-linux-amd64.tar.gz` | Dynamic CUDA 12 + CPU | CPU (ONNX Runtime) |
| `linux-arm64` | `veldr-ai-runtime-linux-arm64.tar.gz` | Dynamic CUDA 12 + CPU | CPU (ONNX Runtime) |
| `windows-amd64` | `veldr-ai-runtime-windows-amd64.zip` | Dynamic CUDA 12 + CPU | CPU (ONNX Runtime) |

All archives unpack flat (no top-level wrapper directory) with relative `@loader_path` / `$ORIGIN` library search paths, required shared libraries, `LICENSE`, and `THIRD_PARTY_NOTICES.txt`.

## Build and Smoke Test

POSIX (macOS / Linux):

```bash
./build.sh
python3 scripts/smoke-test.py dist/stage/darwin-arm64
```

Cross-compile `darwin-amd64` on Apple Silicon macOS:

```bash
TARGET_PLATFORM=darwin-amd64 ./build.sh
```

Windows (PowerShell, Visual Studio 2022/2025 + optional CUDA 12 Toolkit):

```powershell
.\scripts\build-windows.ps1
python scripts\smoke-test.py dist\stage\windows-amd64
```

Release archives and `SHA256SUMS` are written to `dist/release/`. See [THIRD_PARTY_NOTICES.txt](THIRD_PARTY_NOTICES.txt) for upstream versions and licenses.
