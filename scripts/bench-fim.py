"""Replay one-character edits against a local JSONL worker and GGUF model."""

import argparse
import json
import statistics
import subprocess
import time
from pathlib import Path


FIM_MARKERS = {
    "qwen": ("<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"),
    "yi": ("<fim_prefix>", "<fim_suffix>", "<fim_middle>"),
    "deepseek": ("<｜fim▁begin｜>", "<｜fim▁hole｜>", "<｜fim▁end｜>"),
}


def examples():
    for name, header, typed, suffix, line in [
        (
            "Python",
            "def square(x):\n    return ",
            "x * ",
            "\n\nassert square(4) == 16\n",
            "def add_{i}(x):\n    return x + {i}\n\n",
        ),
        (
            "TypeScript",
            "function double(x: number) {\n  return ",
            "x * ",
            "\n}\nconsole.assert(double(3) === 6);\n",
            "const add{i} = (x: number) => x + {i};\n",
        ),
        (
            "Go",
            "func sum(a, b int) int {\n    return ",
            "a + ",
            "\n}\n",
            "func add{i}(x int) int {{ return x + {i} }}\n",
        ),
    ]:
        context = "".join(line.format(i=i) for i in range(70))
        yield name, context + header, typed, suffix


def check_examples(call):
    # Display complete expressions for review. Never execute arbitrary model output.
    cases = [
        ("clamp(x, lo, hi)", "max(lo, ", ")", "clamp(11, 0, 10) == 10"),
        ("ceil_div(a, b)", "", "", "ceil_div(7, 3) == 3"),
        ("normalize_email(email)", "email.", "", "normalize_email(' Foo@EXAMPLE.COM ') == 'foo@example.com'"),
        ("unique_in_order(items)", "list(", ")", "unique_in_order([3, 1, 3, 2]) == [3, 1, 2]"),
        ("is_palindrome(s)", "s == ", "", "is_palindrome('abba')"),
        ("last_or_none(items)", "items[-1] if ", "", "last_or_none([]) is None"),
        ("fahrenheit_to_celsius(f)", "(f - 32) * ", "", "fahrenheit_to_celsius(212) == 100"),
        ("dot(xs, ys)", "sum(", ")", "dot([1,2], [3,4]) == 11"),
        ("file_extension(path)", "path.", "", "file_extension('abc.tar.gz') == 'gz'"),
        ("without_empty(strings)", "[s for s in strings if ", "]", "without_empty([' ', '', 'a']) == ['a']"),
        ("ratio(a, b)", "a / b if ", "", "ratio(5, 0) == 0"),
        ("is_power_of_two(n)", "n > 0 and ", "", "is_power_of_two(8) and not is_power_of_two(6)"),
    ]
    for fn, before, after, test in cases:
        result, _ = call(
            "fim",
            prefix=f"def {fn}:\n    return " + before,
            suffix=after + "\n\nassert " + test + "\n",
            maxTokens=32,
            stop=["\n"],
        )
        print(fn, repr(before + result["text"] + after), "expected:", test)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("worker", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--baseline", action="store_true", help="Allow workers without timings")
    parser.add_argument(
        "--examples", action="store_true", help="Show additional Python completions for manual review"
    )
    parser.add_argument("--format", choices=FIM_MARKERS, default="qwen", help="FIM marker family")
    args = parser.parse_args()
    with subprocess.Popen(
        [args.worker.resolve()], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8"
    ) as proc:
        request_id = 0

        def call(op, **fields):
            nonlocal request_id
            request_id += 1
            if op == "fim" and args.format != "qwen":
                markers = FIM_MARKERS[args.format]
                fields["fimTokens"] = dict(zip(("prefix", "suffix", "middle"), markers))
                fields["stop"] = [*fields.get("stop", []), *markers]
            start = time.perf_counter()
            print(json.dumps(dict(op=op, id=request_id, **fields)), file=proc.stdin, flush=True)
            result = json.loads(proc.stdout.readline())
            elapsed = (time.perf_counter() - start) * 1000
            assert result["id"] == request_id and result["ok"], result
            return result, elapsed

        def load(role):
            result, _ = call("load", role=role, modelPath=str(args.model.resolve()), ctxSize=2048)
            print(role, result["activeBackend"])

        load("fim")
        call("fim", prefix="x = ", maxTokens=2)
        edits = []
        for name, prefix, typed, suffix in examples():
            for i in range(len(typed) + 1):
                fields = dict(prefix=prefix + typed[:i], suffix=suffix, maxTokens=16, stop=["\n"])
                result, ms = call("fim", **fields)
                if i:
                    edits.append(ms)
                print(
                    name,
                    repr(typed[:i]),
                    f"{ms:.1f}ms",
                    result["inputTokens"],
                    result.get("timings"),
                    repr(result["text"]),
                    flush=True,
                )
                if not args.baseline:
                    t = result["timings"]
                    assert t["prefillMs"] >= 0 and t["decodeMs"] >= 0
                    if i:
                        assert result["inputTokens"] // 2 < t["reusedTokens"] < result["inputTokens"]
        print(f"Median edit latency ({len(edits)} requests): {statistics.median(edits):.1f}ms")
        if not args.baseline:
            repeat, _ = call("fim", **fields)
            assert repeat["timings"]["reusedTokens"] == result["inputTokens"] - 1
            assert repeat["text"] == result["text"]
            call("unload", role="fim")
            load("fim")
            fresh, _ = call("fim", **fields)
            assert fresh["timings"]["reusedTokens"] == 0
            assert fresh["text"] == result["text"]
        if args.examples:
            check_examples(call)
        if not args.baseline:
            call("unload", role="fim")
            load("text")
            for i in range(2):
                r, _ = call("generate", user="Write a short Python function.", maxTokens=3)
                assert r["timings"]["reusedTokens"] == (r["inputTokens"] - 1 if i else 0)
        proc.stdin.close()
        exit_code = proc.wait(timeout=30)
        assert exit_code == 0, exit_code


if __name__ == "__main__":
    main()
