"""Single-GPU correctness suite including the actual scheduler, without benchmarks."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import torch


def main():
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/glm",
            "tests/core/test_radix_lifecycle.py",
            "tests/core/test_cache_contract.py",
            "-q",
            "-o",
            "addopts=",
        ],
        check=True,
    )
    with tempfile.TemporaryDirectory(prefix="glm-functional-") as directory:
        fixture = str(Path(directory, "tiny"))
        base = [sys.executable, "scripts/glm_smoke.py", "--model-dir", fixture]
        subprocess.run(base + ["--create-fixture"], check=True)
        results = {}
        logits = {}
        for backend, cache in [("reference", "naive"), ("native", "naive"), ("native", "radix")]:
            output = str(Path(directory, f"{backend}-{cache}.json"))
            logits_file = str(Path(directory, f"{backend}-{cache}.pt"))
            subprocess.run(
                base
                + [
                    "--backend",
                    backend,
                    "--cache",
                    cache,
                    "--output",
                    output,
                    "--logits-output",
                    logits_file,
                ],
                check=True,
            )
            results[backend, cache] = json.loads(Path(output).read_text())
            logits[backend, cache] = torch.load(logits_file, weights_only=True)
        assert results["native", "naive"]["first"] == results["native", "radix"]["first"]
        assert results["native", "naive"]["second"] == results["native", "radix"]["second"]
        # Same fixed weights, token fixture and greedy sampling in both backends.
        assert results["reference", "naive"]["first"] == results["native", "naive"]["first"]
        for phase in ("first", "second"):
            torch.testing.assert_close(
                logits["native", "radix"][phase],
                logits["native", "naive"][phase],
                rtol=0.03,
                atol=0.015,
            )
            torch.testing.assert_close(
                logits["native", "naive"][phase],
                logits["reference", "naive"][phase],
                rtol=0.05,
                atol=0.025,
            )
        print(
            "PASS: native/reference generation, cache on/off, backfill, COW, failure cleanup",
            flush=True,
        )


if __name__ == "__main__":
    main()
