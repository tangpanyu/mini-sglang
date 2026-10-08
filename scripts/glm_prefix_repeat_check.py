"""Repeat the trained GLM piece in independent TP1 processes, then compare on CPU.

Each framework/configuration runs twice. Whole/chunk and cross-framework
differences are diagnostics, never substituted for the repeatability criterion.
Existing output directories are refused; jobs are serial and have hard timeouts.
"""

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
from pathlib import Path

import torch
from glm_artifact import checkpoint_identity
from glm_prefix_compare import metrics


def tensor_comparison(actual, expected):
    if actual.shape != expected.shape or actual.dtype != expected.dtype:
        raise ValueError("Repeat tensor shape/dtype changed")
    if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise ValueError("Repeat tensor is not finite")
    difference = (actual.double() - expected.double()).abs()
    return {
        "shape": list(actual.shape),
        "dtype": str(actual.dtype),
        "numel": actual.numel(),
        "exact_equal": torch.equal(actual, expected),
        "bitwise_equal": torch.equal(
            actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
        ),
        "max_abs": float(difference.max()) if actual.numel() else 0.0,
        "mean_abs": float(difference.mean()) if actual.numel() else 0.0,
        "different_elements": int(torch.count_nonzero(difference)),
    }


def same_runtime(actual, expected):
    # SGLang assigns a timestamp/random suffix to its logging ID per process.
    # Keep the original IDs in artifacts; ignore only this non-compute field.
    copies = [json.loads(json.dumps(value)) for value in (actual, expected)]
    for value in copies:
        value["environment"].pop("SGLANG_RUN_ID", None)
    return copies[0] == copies[1]


def source_identity(repository, sglang_source, comparison_snapshot=None):
    def digest(paths, base):
        result = hashlib.sha256()
        for path in sorted(paths):
            result.update(str(path.relative_to(base)).encode() + b"\0")
            data = path.read_bytes()
            if comparison_snapshot is not None and path == Path(__file__).resolve():
                data = comparison_snapshot.read_bytes()
            result.update(data)
        return result.hexdigest()

    mini = list((repository / "python/minisgl").rglob("*.py"))
    mini += list((repository / "scripts").rglob("*.py"))
    sg_root = sglang_source / "python/sglang"
    sg = [
        p
        for p in sg_root.rglob("*")
        if p.is_file() and p.suffix in (".py", ".cu", ".cuh", ".cpp", ".h")
    ]
    patch = subprocess.check_output(
        ["git", "-C", str(sglang_source), "diff", "HEAD", "--binary", "--", "python/sglang"]
    )
    return {
        "mini_source_sha256": digest(mini, repository),
        "sglang_source_sha256": digest(sg, sglang_source),
        "sglang_commit": subprocess.check_output(
            ["git", "-C", str(sglang_source), "rev-parse", "HEAD"], text=True
        ).strip(),
        "sglang_python_patch_sha256": hashlib.sha256(patch).hexdigest(),
    }, patch


def run_job(command, environment, log, timeout):
    with log.open("w") as output:
        process = subprocess.Popen(
            command,
            env=environment,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            code = process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise TimeoutError(f"Job exceeded {timeout}s; see {log}") from None
        if code:
            raise RuntimeError(f"Job exited {code}; see {log}")


def read_json(path):
    return json.loads(path.read_text())


def load_sglang(directory, expected_rows, num_layers):
    teacher = torch.load(directory / "teacher.pt", map_location="cpu", weights_only=True)
    capture = directory / "prompt-0"
    rows = [
        len(torch.load(p, map_location="cpu", weights_only=True))
        for p in sorted(capture.glob("*.pt"))
    ]
    if rows != expected_rows or len(teacher["logits"]) != 1:
        raise ValueError(f"Unexpected actual SGLang prefill rows: {rows}")
    tensors = {"logits": teacher["logits"][0]}
    for layer in range(num_layers):
        parts = [
            torch.load(p, map_location="cpu", weights_only=True)
            for p in sorted((capture / "layers").glob(f"layer-{layer:02d}-*.pt"))
        ]
        if not parts or any(p["residual"] is not None for p in parts):
            raise ValueError("Unexpected trained-piece residual/layer capture")
        tensors[f"layer_{layer}"] = torch.cat([p["hidden_states"] for p in parts])
    return teacher["prompts"], tensors, read_json(capture / "runtime.json"), rows


def compare_runs(root, identity, config_sha256, ids, num_layers):
    report = {"comparisons": {}, "whole_vs_chunk": {}, "cross_framework": {}}
    sg_logits, mini_logits = {}, {}
    for mode, counts in (("whole", [len(ids)]), ("chunk", [64, 64, 6])):
        runs = []
        for repeat in ("a", "b"):
            label = f"sglang-{mode}-{repeat}"
            metadata = read_json(root / f"{label}.json")
            assert metadata["checkpoint_identity"] == identity
            assert metadata["config_sha256"] == config_sha256
            assert metadata["requested_chunk_size"] == (512 if mode == "whole" else 64)
            prompts, tensors, runtime, rows = load_sglang(root / label, counts, num_layers)
            assert prompts == metadata["prompts"] == [ids]
            first = metadata["first"][0]["output_ids"]
            repeated = metadata["repeat"][0]["output_ids"]
            hit = metadata["repeat"][0]["meta_info"]["cached_tokens"]
            assert len(first) == 4 and hit == 128
            runs.append((tensors, runtime, first, repeated, rows))
        assert same_runtime(runs[0][1], runs[1][1]), "SGLang worker runtime changed"
        report["comparisons"][f"sglang_{mode}"] = {
            "runtime": runs[0][1],
            "runtime_run_ids": [r[1]["environment"].get("SGLANG_RUN_ID") for r in runs],
            "actual_prefill_rows": runs[0][4],
            "greedy_equal": runs[0][2] == runs[0][3] == runs[1][2] == runs[1][3],
            "greedy": [r[2] for r in runs],
            "tensors": {k: tensor_comparison(v, runs[1][0][k]) for k, v in runs[0][0].items()},
        }
        sg_logits[mode] = runs[0][0]["logits"]
    report["whole_vs_chunk"]["sglang"] = metrics(sg_logits["whole"], sg_logits["chunk"])
    for backend in ("reference", "native"):
        runs = []
        metadata = []
        for repeat in ("a", "b"):
            label = f"mini-{backend}-{repeat}"
            m = read_json(root / f"{label}.json")
            assert m["checkpoint_identity"] == identity and m["config_sha256"] == config_sha256
            assert m["input_ids"] == ids and m["random_seed"] == 0 and m["tp"] == 1
            assert list(m["cases"]) == [backend]
            metadata.append(m)
            data = torch.load(root / label / f"{backend}.pt", map_location="cpu", weights_only=True)
            assert data["ids"].tolist() == ids
            runs.append(data)
        assert same_runtime(metadata[0]["runtime"], metadata[1]["runtime"]), "Mini runtime changed"
        for mode in ("whole", "chunked"):
            tensors = dict(runs[0][mode])
            other = dict(runs[1][mode])
            tensors.update(runs[0][f"{mode}_layers"])
            other.update(runs[1][f"{mode}_layers"])
            assert tensors.keys() == other.keys()
            report["comparisons"][f"mini_{backend}_{mode}"] = {
                "runtime": metadata[0]["runtime"],
                "tensors": {k: tensor_comparison(v, other[k]) for k, v in tensors.items()},
            }
        whole, chunk = runs[0]["whole"]["logits"], runs[0]["chunked"]["logits"]
        report["whole_vs_chunk"][f"mini_{backend}"] = metrics(whole, chunk)
        mini_logits[backend] = (whole, chunk)
    for backend, (whole, chunk) in mini_logits.items():
        report["cross_framework"][f"mini_{backend}_whole_vs_sglang"] = metrics(
            whole, sg_logits["whole"]
        )
        report["cross_framework"][f"mini_{backend}_chunk_vs_sglang"] = metrics(
            chunk, sg_logits["chunk"]
        )
    passed = all(
        value.get("greedy_equal", True)
        and all(t["exact_equal"] and t["bitwise_equal"] for t in value["tensors"].values())
        for value in report["comparisons"].values()
    )
    report["status"] = "PASS_REPEATABILITY_ONLY" if passed else "FAIL_REPEATABILITY"
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--inputs-json", required=True, type=Path)
    parser.add_argument("--sglang-python", required=True, type=Path)
    parser.add_argument("--sglang-source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument(
        "--compare-only", action="store_true", help="Reanalyse completed jobs on CPU"
    )
    args = parser.parse_args()
    if args.timeout <= 0:
        parser.error("--timeout must be positive")
    root, model, sg_source = (
        args.output.resolve(),
        args.model.resolve(),
        args.sglang_source.resolve(),
    )
    repository = Path(__file__).resolve().parents[1]
    ids = read_json(model / "diagnostic.json")["input_ids"]
    config = read_json(model / "config.json")["text_config"]
    if read_json(args.inputs_json) != [ids] or len(ids) != 134 or config["num_hidden_layers"] != 3:
        raise ValueError("This experiment requires the three-layer, 134-token trained piece")
    if config["layer_types"] != ["linear_attention"] * 3 or config["vocab_size"] != 20:
        raise ValueError("Expected three KDA layers and 20 selected vocabulary rows")
    identity = checkpoint_identity(model)
    config_sha256 = hashlib.sha256((model / "config.json").read_bytes()).hexdigest()
    if args.compare_only:
        manifest = read_json(root / "manifest.json")
        assert len(manifest["jobs"]) == 8 and all(
            job["status"] == "COMPLETED" for job in manifest["jobs"]
        ), "Cannot compare incomplete execution"
        assert manifest["sources_before"] == manifest["sources_after"]
        execution_sources, _ = source_identity(
            repository, sg_source, root / "sources/glm_prefix_repeat_check.py"
        )
        assert execution_sources == manifest["sources_before"], "Model/worker source changed"
        assert identity == manifest["checkpoint_identity"]
        assert config_sha256 == manifest["config_sha256"] and ids == manifest["input_ids"]
        report = compare_runs(root, identity, config_sha256, ids, config["num_hidden_layers"])
        report["manifest"] = manifest  # Preserve the first failed aggregation, if any.
        report["analysis"] = {
            "mode": "CPU_COMPARE_ONLY_NO_MODEL_RERUN",
            "comparison_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "ignored_runtime_fields": ["environment.SGLANG_RUN_ID"],
            "execution_runner_sha256": hashlib.sha256(
                (root / "sources/glm_prefix_repeat_check.py").read_bytes()
            ).hexdigest(),
        }
        (root / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"status": report["status"], "report": str(root / "report.json")}))
        if report["status"] != "PASS_REPEATABILITY_ONLY":
            raise RuntimeError("Repeated executions differed; report saved")
        return
    root.mkdir(parents=True, exist_ok=False)
    sources, patch = source_identity(repository, sg_source)
    (root / "sglang-python.patch").write_bytes(patch)
    (root / "sources").mkdir()
    shutil.copy2(__file__, root / "sources/glm_prefix_repeat_check.py")
    jobs = []
    for mode, chunk in (("whole", 512), ("chunk", 64)):
        for repeat in ("a", "b"):
            label = f"sglang-{mode}-{repeat}"
            jobs.append(
                (
                    label,
                    str(args.sglang_python.resolve()),
                    sg_source / "python",
                    [
                        str(repository / "scripts/glm_sglang_baseline.py"),
                        "--model",
                        str(model),
                        "--inputs-json",
                        str(args.inputs_json.resolve()),
                        "--chunk-size",
                        str(chunk),
                        "--mamba-cache-size",
                        "32",
                        "--trace-layers",
                        "--raw-output",
                        str(root / label),
                        "--output",
                        str(root / f"{label}.json"),
                    ],
                )
            )
    for backend in ("reference", "native"):
        for repeat in ("a", "b"):
            label = f"mini-{backend}-{repeat}"
            jobs.append(
                (
                    label,
                    sys.executable,
                    repository / "python",
                    [
                        str(repository / "scripts/glm_prefix_diagnose.py"),
                        "--model",
                        str(model),
                        "--backends",
                        backend,
                        "--tensor-output",
                        str(root / label),
                        "--output",
                        str(root / f"{label}.json"),
                    ],
                )
            )
    manifest = {
        "status": "RUNNING",
        "scope": "Trained GLM piece; RTX/TP1; 134 tokens; 20 vocabulary rows",
        "criterion": "finite, same shape/dtype, exact and bytewise equality; no tolerance",
        "checkpoint_identity": identity,
        "config_sha256": config_sha256,
        "input_ids": ids,
        "sources_before": sources,
        "jobs": [],
        "timeout_per_job_seconds": args.timeout,
        "limits": [
            "Not official full-model acceptance; no DSA, MoE or TP collectives",
            "SGLang recurrent/conv state and Mini greedy not captured",
            "JIT caches are reused; every model/state is newly initialized",
        ],
    }
    manifest_path = root / "manifest.json"
    try:
        for label, python, package_root, arguments in jobs:
            current, _ = source_identity(repository, sg_source)
            assert current == sources, "Source changed between jobs"
            env = dict(os.environ, PYTHONHASHSEED="0")
            env["PYTHONPATH"] = os.pathsep.join((str(repository / "scripts"), str(package_root)))
            command = [python, *arguments]
            job = {
                "label": label,
                "command": command,
                "status": "RUNNING",
                "pythonpath": env["PYTHONPATH"],
                "log": str(root / f"{label}.log"),
            }
            manifest["jobs"].append(job)
            manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
            print(f"Running {label}", flush=True)
            run_job(command, env, Path(job["log"]), args.timeout)
            job["status"] = "COMPLETED"
        after, _ = source_identity(repository, sg_source)
        assert after == sources, "Source changed during experiment"
        assert checkpoint_identity(model) == identity
        assert hashlib.sha256((model / "config.json").read_bytes()).hexdigest() == config_sha256
        manifest["sources_after"] = after
        manifest["status"] = "EXECUTION_COMPLETE"
        report = compare_runs(root, identity, config_sha256, ids, config["num_hidden_layers"])
        report["manifest"] = manifest
        (root / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(
            json.dumps({"status": report["status"], "report": str(root / "report.json")}),
            flush=True,
        )
        if report["status"] != "PASS_REPEATABILITY_ONLY":
            raise RuntimeError("Repeated executions differed; report saved")
    except Exception as error:
        manifest["status"] = "FAILED"
        manifest["error"] = str(error)
        raise
    finally:
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
