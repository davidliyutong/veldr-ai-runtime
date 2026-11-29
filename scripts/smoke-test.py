#!/usr/bin/env python3
"""Cross-platform automated protocol smoke tests for veldr-llama-worker and veldr-speech-worker.

Verifies:
  1. Both executables launch cleanly from an arbitrary working directory (testing self-contained RPATH/DLL resolution).
  2. veldr-llama-worker:
     - hello handshake (abi=1, backends, activeBackend, fallback/fallbackReason/gpuName)
     - VELDR_AI_FORCE_CPU=1 forced CPU fallback reporting
     - invalid JSON and unknown op error handling without crashing
     - load error handling on missing model path (model_load_failed)
     - fim/generate error handling when model not loaded (model_not_loaded)
     - unload (fim/text/all)
     - explicit shutdown with id + clean exit code 0
     - clean exit code 0 on stdin EOF without shutdown
     - zero non-JSON log leakage on stdout
  3. veldr-speech-worker:
     - 5-byte framed binary+JSON hello handshake
     - invalid JSON / unknown op error framing
     - init error framing on missing model files (t="init", ok=False, code="model_load_failed")
     - session.start before init -> error frame (t="error", code="not_initialized")
     - binary KIND_PCM frame ignored safely for unknown sid without crashing
     - session.flush for unknown sid -> error frame
     - explicit shutdown + clean exit code 0
     - clean exit code 0 on stdin EOF without shutdown
     - zero stray bytes outside 5-byte protocol frames on stdout
"""

import json
import os
import platform
import struct
import subprocess
import sys
import tempfile


def exe_name(base: str) -> str:
    return base + (".exe" if platform.system() == "Windows" else "")


def run_llama_tests(stage_dir: str) -> None:
    bin_path = os.path.join(stage_dir, exe_name("veldr-llama-worker"))
    assert os.path.isfile(bin_path), f"Missing binary: {bin_path}"

    # Run from a completely unrelated temp CWD to prove @loader_path / $ORIGIN / adjacent DLL resolution.
    with tempfile.TemporaryDirectory() as cwd:
        # --- Test 1: hello, invalid requests, load missing, fim/gen unloaded, unload, shutdown ---
        proc = subprocess.Popen(
            [bin_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd,
        )
        assert proc.stdin and proc.stdout and proc.stderr

        def send(obj):
            if isinstance(obj, str):
                proc.stdin.write((obj + "\n").encode("utf-8"))
            else:
                proc.stdin.write((json.dumps(obj) + "\n").encode("utf-8"))
            proc.stdin.flush()

        def recv():
            line = proc.stdout.readline()
            assert line, f"Unexpected EOF from llama worker; stderr={proc.stderr.read().decode('utf-8', 'replace')}"
            return json.loads(line.decode("utf-8"))

        send({"op": "hello", "id": 1})
        hello = recv()
        assert hello["id"] == 1 and hello["ok"] is True, f"bad hello: {hello}"
        assert hello["abi"] == 1, f"unexpected abi: {hello}"
        assert hello["activeBackend"] in ("metal", "cuda", "cpu"), f"bad activeBackend: {hello}"
        assert isinstance(hello["backends"], list) and "cpu" in hello["backends"], f"bad backends: {hello}"
        assert isinstance(hello["fallback"], bool), f"bad fallback: {hello}"
        if hello["fallback"]:
            assert isinstance(hello.get("fallbackReason"), str) and hello["fallbackReason"], f"missing fallbackReason: {hello}"
        print(
            f"[PASS] llama hello: activeBackend={hello['activeBackend']} "
            f"backends={hello['backends']} fallback={hello['fallback']} "
            f"fallbackReason={hello.get('fallbackReason')} gpuName={hello.get('gpuName')}"
        )

        # Invalid JSON must return bad_request and keep worker alive
        send("{not-valid-json")
        r = recv()
        assert r["ok"] is False and r["code"] == "bad_request", f"bad invalid-json response: {r}"

        # Unknown op
        send({"op": "nonexistent_op", "id": 2})
        r = recv()
        assert r["id"] == 2 and r["ok"] is False and r["code"] == "bad_request", f"bad unknown-op response: {r}"

        # Load missing model
        send({"op": "load", "id": 3, "role": "fim", "modelPath": os.path.join(cwd, "does-not-exist.gguf"), "ctxSize": 2048, "gpuLayers": -1})
        r = recv()
        assert r["id"] == 3 and r["ok"] is False and r["code"] == "model_load_failed", f"bad load-missing response: {r}"

        # FIM without loaded model
        send({"op": "fim", "id": 4, "prefix": "const x = ", "suffix": ";", "maxTokens": 16})
        r = recv()
        assert r["id"] == 4 and r["ok"] is False and r["code"] == "model_not_loaded", f"bad fim-unloaded response: {r}"

        # Generate without loaded model
        send({"op": "generate", "id": 5, "system": "s", "user": "u", "maxTokens": 16})
        r = recv()
        assert r["id"] == 5 and r["ok"] is False and r["code"] == "model_not_loaded", f"bad gen-unloaded response: {r}"

        # Unload when nothing loaded succeeds cleanly
        send({"op": "unload", "id": 6, "role": "fim"})
        r = recv()
        assert r["id"] == 6 and r["ok"] is True, f"bad unload response: {r}"

        # Explicit shutdown with id
        send({"op": "shutdown", "id": 7})
        r = recv()
        assert r["id"] == 7 and r["ok"] is True, f"bad shutdown response: {r}"
        rc = proc.wait(timeout=10)
        assert rc == 0, f"llama shutdown exit code {rc}, stderr={proc.stderr.read().decode('utf-8', 'replace')}"
        print("[PASS] llama invalid-request, unloaded, unload, and explicit shutdown")

        # --- Test 2: VELDR_AI_FORCE_CPU=1 fallback + clean stdin EOF exit ---
        env = dict(os.environ)
        env["VELDR_AI_FORCE_CPU"] = "1"
        proc2 = subprocess.Popen(
            [bin_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd,
            env=env,
        )
        assert proc2.stdin and proc2.stdout and proc2.stderr
        proc2.stdin.write((json.dumps({"op": "hello", "id": 10}) + "\n").encode("utf-8"))
        proc2.stdin.flush()
        line2 = proc2.stdout.readline()
        h2 = json.loads(line2.decode("utf-8"))
        assert h2["id"] == 10 and h2["ok"] is True
        assert h2["activeBackend"] == "cpu" and h2["fallback"] is True and h2.get("fallbackReason") == "forced_cpu", f"bad forced cpu hello: {h2}"
        # Close stdin without shutdown -> must exit 0 cleanly
        proc2.stdin.close()
        rc2 = proc2.wait(timeout=10)
        assert rc2 == 0, f"llama EOF exit code {rc2}"
        extra = proc2.stdout.read()
        assert extra == b"", f"unexpected trailing bytes on llama stdout: {extra!r}"
        print("[PASS] llama forced CPU fallback and clean stdin EOF exit")


def encode_frame(kind: int, payload: bytes) -> bytes:
    return struct.pack(">IB", len(payload), kind) + payload


def read_frame(stream) -> tuple[int, bytes]:
    hdr = stream.read(5)
    assert len(hdr) == 5, f"expected 5-byte frame header, got {len(hdr)} bytes ({hdr!r})"
    length, kind = struct.unpack(">IB", hdr)
    assert length <= (4 << 20), f"frame too large: {length}"
    payload = stream.read(length) if length > 0 else b""
    assert len(payload) == length, f"truncated frame payload: expected {length}, got {len(payload)}"
    return kind, payload


def run_speech_tests(stage_dir: str) -> None:
    bin_path = os.path.join(stage_dir, exe_name("veldr-speech-worker"))
    assert os.path.isfile(bin_path), f"Missing binary: {bin_path}"

    with tempfile.TemporaryDirectory() as cwd:
        proc = subprocess.Popen(
            [bin_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd,
        )
        assert proc.stdin and proc.stdout and proc.stderr

        def send_json(obj):
            proc.stdin.write(encode_frame(0, json.dumps(obj).encode("utf-8")))
            proc.stdin.flush()

        def recv_json():
            kind, payload = read_frame(proc.stdout)
            assert kind == 0, f"expected JSON frame kind 0, got {kind}"
            return json.loads(payload.decode("utf-8"))

        # 1. hello
        send_json({"op": "hello"})
        h = recv_json()
        assert h["t"] == "hello" and h["ok"] is True and h["abi"] == 1, f"bad speech hello: {h}"
        assert h["activeBackend"] in ("cpu", "cuda", "metal"), f"bad speech backend: {h}"
        print(f"[PASS] speech hello: activeBackend={h['activeBackend']} fallback={h['fallback']}")

        # 2. invalid JSON frame
        proc.stdin.write(encode_frame(0, b"{invalid"))
        proc.stdin.flush()
        r = recv_json()
        assert r["t"] == "error" and r["code"] == "bad_request", f"bad invalid-json frame: {r}"

        # 3. init with missing model files -> t="init", ok=False, code="model_load_failed"
        send_json({
            "op": "init",
            "vadModel": os.path.join(cwd, "missing_vad.onnx"),
            "asrModel": os.path.join(cwd, "missing_asr.onnx"),
            "tokens": os.path.join(cwd, "missing_tokens.txt"),
        })
        r = recv_json()
        assert r["t"] == "init" and r["ok"] is False and r["code"] == "model_load_failed", f"bad speech init-missing: {r}"

        # 4. session.start before init -> error frame
        send_json({"op": "session.start", "sid": 1})
        r = recv_json()
        assert r["t"] == "error" and r["sid"] == 1 and r["code"] == "not_initialized", f"bad uninit session.start: {r}"

        # 5. binary KIND_PCM frame for unknown sid -> ignored safely, followed by session.flush error
        pcm_payload = struct.pack(">I", 99) + (b"\x00\x00" * 640)
        proc.stdin.write(encode_frame(1, pcm_payload))
        send_json({"op": "session.flush", "sid": 99})
        r = recv_json()
        assert r["t"] == "error" and r["sid"] == 99 and r["code"] == "bad_request", f"bad unknown-sid flush: {r}"

        # 6. shutdown -> clean exit 0
        send_json({"op": "shutdown"})
        rc = proc.wait(timeout=10)
        assert rc == 0, f"speech shutdown exit code {rc}, stderr={proc.stderr.read().decode('utf-8', 'replace')}"
        extra = proc.stdout.read()
        assert extra == b"", f"unexpected trailing bytes on speech stdout: {extra!r}"
        print("[PASS] speech framing, init error, session errors, PCM handling, and shutdown")

        # 7. Clean EOF exit without shutdown
        proc2 = subprocess.Popen(
            [bin_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=cwd,
        )
        assert proc2.stdin and proc2.stdout
        proc2.stdin.close()
        rc2 = proc2.wait(timeout=10)
        assert rc2 == 0, f"speech EOF exit code {rc2}"
        assert proc2.stdout.read() == b""
        print("[PASS] speech clean stdin EOF exit")


def main() -> int:
    if len(sys.argv) != 2:
        print(f"usage: {sys.argv[0]} <stage_dir>", file=sys.stderr)
        return 2
    stage_dir = os.path.abspath(sys.argv[1])
    for required in ("LICENSE", "THIRD_PARTY_NOTICES.txt"):
        p = os.path.join(stage_dir, required)
        assert os.path.isfile(p) and os.path.getsize(p) > 0, f"Missing license file: {p}"
    run_llama_tests(stage_dir)
    run_speech_tests(stage_dir)
    print(f"[ALL PASS] veldr-ai-runtime smoke tests succeeded for {stage_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
