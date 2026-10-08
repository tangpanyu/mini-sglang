"""Separate Torch and Triton effects using immutable package overlays.

The four eager Mini runs share Python, all other dependencies, CUDA libraries,
weights and code. Same-Triton pairs also share JIT/autotune cache. Never infer a
single-version effect until actual libraries and selected configs are checked.
"""

import argparse
import hashlib
import importlib.metadata
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch
import transformers.utils as transformers_utils
import transformers.utils.import_utils as transformers_import_utils

# Text-only GLM does not use torchvision. Apply the same optional-import policy
# in every case instead of replacing its Torch-dependent binary in one case.
if "--worker" in sys.argv:
    transformers_utils.is_torchvision_available = lambda: False
    transformers_import_utils.is_torchvision_available = lambda: False

from glm_align_path import load_fla
from glm_artifact import checkpoint_identity, runtime_identity
from glm_operator_ablate import difference
from glm_prefix_compare import metrics
from glm_prefix_repeat_check import source_identity
from glm_tp_check import evaluate
from minisgl.models.glm5_flash import Glm5FlashForCausalLM
from minisgl.models.glm_config import GlmConfig
from minisgl.models.glm_weight import load_glm_weights


def prepare_controls(root, base_site, newer_site):
    """Create real Torch paths so ELF ORIGIN uses one common CUDA dependency tree."""
    root.mkdir(parents=True, exist_ok=False)
    manifest = {}
    for version, source in (("2.13.0", base_site), ("2.14.0", newer_site)):
        overlay = root / f"torch-{version}"
        overlay.mkdir()
        for name in ("torch", "torchgen", "functorch"):
            shutil.copytree(
                source / name,
                overlay / name,
                copy_function=os.link,
                ignore=shutil.ignore_patterns("__pycache__"),
            )
        shutil.copytree(
            source / f"torch-{version}.dist-info",
            overlay / f"torch-{version}.dist-info",
            copy_function=os.link,
        )
        for name in ("nvidia", "cuda"):
            (overlay / name).symlink_to(base_site / name, target_is_directory=True)
        manifest[version] = {
            "overlay": str(overlay.resolve()),
            "original_source": str(source / "torch"),
            "common_cuda_dependencies": str(base_site / "nvidia"),
        }
    for version, source in (("3.7.1", base_site), ("3.8.0", newer_site)):
        overlay = root / f"triton-{version}"
        overlay.mkdir()
        shutil.copytree(
            source / "triton",
            overlay / "triton",
            copy_function=os.link,
            ignore=shutil.ignore_patterns("__pycache__"),
        )
        shutil.copytree(
            source / f"triton-{version}.dist-info",
            overlay / f"triton-{version}.dist-info",
            copy_function=os.link,
        )
        manifest["triton-" + version] = {
            "overlay": str(overlay.resolve()),
            "original_source": str(source / "triton"),
        }
    (root / "environment-controls.json").write_text(json.dumps(manifest, indent=2) + "\n")


def cuda_libraries():
    prefixes = (
        "libcuda.",
        "libcudart",
        "libcublas",
        "libcudnn",
        "libcusparse",
        "libcusolver",
        "libcufft",
        "libcurand",
        "libnvrtc",
        "libnvJitLink",
        "libnccl",
        "libnvshmem",
    )
    result = {}
    for line in Path("/proc/self/maps").read_text().splitlines():
        path = Path(line.split()[-1])
        if path.is_absolute() and path.name.startswith(prefixes) and path.exists():
            path = path.resolve()
            stat = path.stat()
            result[path.name] = {
                "path": str(path),
                "device": stat.st_dev,
                "inode": stat.st_ino,
                "size": stat.st_size,
                "mtime_ns": stat.st_mtime_ns,
            }
    if not any(name.startswith("libcublas") for name in result):
        raise ValueError("CUDA library audit did not capture cuBLAS")
    return result


def package_versions():
    result = {}
    for item in importlib.metadata.distributions():
        result.setdefault(item.metadata["Name"].lower(), item.version)
    return result


def autotune_configs():
    from triton.runtime.autotuner import Autotuner

    result, seen = {}, set()
    for name, module in sorted(sys.modules.items()):
        if not name.startswith("fla.") or module is None:
            continue
        for member, value in sorted(vars(module).items()):
            visited = set()
            while not isinstance(value, Autotuner) and id(value) not in visited:
                visited.add(id(value))
                value = getattr(value, "fn", None)
                if value is None:
                    break
            if not isinstance(value, Autotuner) or id(value) in seen:
                continue
            seen.add(id(value))
            if value.cache:
                result[name + "." + member] = {
                    repr(key): config.all_kwargs() for key, config in value.cache.items()
                }
    return result


def require_control(actual, expected, changed):
    if changed not in ("torch", "triton"):
        raise ValueError("Only a Torch or Triton factor is supported")
    if actual["packages"][changed] == expected["packages"][changed]:
        raise ValueError("Target package version did not change")
    for key in (
        "python",
        "torch_cuda",
        "gpu",
        "capability",
        "allow_tf32",
        "allow_bf16_reduced_precision_reduction",
        "float32_matmul_precision",
        "deterministic_algorithms",
        "environment",
    ):
        if actual["runtime"][key] != expected["runtime"][key]:
            raise ValueError(f"Non-target runtime changed: {key}")
    a, b = dict(actual["packages"]), dict(expected["packages"])
    a.pop(changed)
    b.pop(changed)
    if a != b:
        raise ValueError("Non-target package versions changed")
    for key in (
        "cuda_libraries",
        "checkpoint_identity",
        "config_sha256",
        "input_ids",
        "sources",
        "fla_sha256",
    ):
        if actual[key] != expected[key]:
            raise ValueError(f"Non-target control changed: {key}")
    if changed == "torch" and actual["autotune_configs"] != expected["autotune_configs"]:
        raise ValueError("Triton autotune configurations changed in a Torch-only comparison")


@torch.inference_mode()
def worker(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    report = {"status": "RUNNING"}
    try:
        runtime = runtime_identity(torch)
        if (
            runtime["packages"]["torch"] != args.torch_version
            or runtime["packages"]["triton"] != args.triton_version
        ):
            raise ValueError("Imported package version does not match the isolated case")
        identity = checkpoint_identity(args.model)
        config_hash = hashlib.sha256((args.model / "config.json").read_bytes()).hexdigest()
        fixture = json.loads((args.model / "diagnostic.json").read_text())
        ids = torch.tensor(fixture["input_ids"])
        config = GlmConfig.from_hf(json.loads((args.model / "config.json").read_text()))
        if config.num_layers != 3 or config.vocab_size != 20 or len(ids) != 134:
            raise ValueError("Expected the original trained three-layer diagnostic")
        sources, _ = source_identity(Path(__file__).resolve().parents[1], args.sglang_source)
        h = hashlib.sha256()
        for path in sorted(args.fla_source.rglob("*.py")):
            h.update(str(path.relative_to(args.fla_source)).encode() + b"\0")
            h.update(path.read_bytes())
        torch.manual_seed(0)
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("meta"):
            model = Glm5FlashForCausalLM(config, 0, 1)
        load_glm_weights(model, args.model, "cuda")
        load_fla(args.fla_source)
        report.update(
            {
                "runtime": runtime,
                "packages": package_versions(),
                "checkpoint_identity": identity,
                "config_sha256": config_hash,
                "input_ids": ids.tolist(),
                "sources": sources,
                "fla_sha256": h.hexdigest(),
                "torch_source": torch.__file__,
                "triton_cache_dir": os.environ["TRITON_CACHE_DIR"],
                "optional_torchvision_import_disabled": True,
            }
        )
        trace = []
        handles = [
            layer.register_forward_hook(
                lambda _m, _a, out, i=i: trace.append((i, out.detach().cpu().clone()))
            )
            for i, layer in enumerate(model.model.layers)
        ]
        tensors = {}
        for backend in ("reference", "native"):
            data = {}
            for mode, counts in (("whole", [134]), ("chunk", [64, 64, 6])):
                trace.clear()
                data[mode] = evaluate(model, ids, counts, backend)
                data[f"{mode}_layers"] = {
                    str(i): torch.cat([x for index, x in trace if index == i]) for i in range(3)
                }
            tensors[backend] = data
            print(
                json.dumps(
                    {
                        "backend": backend,
                        "whole_chunk_max": metrics(
                            data["whole"]["logits"], data["chunk"]["logits"]
                        )["raw_max_abs"],
                    }
                ),
                flush=True,
            )
        for handle in handles:
            handle.remove()
        torch.save(tensors, root / "tensors.pt")
        report["cuda_libraries"] = cuda_libraries()
        report["autotune_configs"] = autotune_configs()
        after, _ = source_identity(Path(__file__).resolve().parents[1], args.sglang_source)
        if after != sources:
            raise ValueError("Sources changed during worker execution")
        report["status"] = "COMPLETED"
    except Exception as error:
        report["status"] = "FAILED"
        report["error"] = repr(error)
        raise
    finally:
        (root / "report.json").write_text(json.dumps(report, indent=2, default=str) + "\n")


def compare_pair(root, first, second, changed):
    a = json.loads((root / first / "report.json").read_text())
    b = json.loads((root / second / "report.json").read_text())
    if a["status"] != "COMPLETED" or b["status"] != "COMPLETED":
        raise ValueError("Cannot compare incomplete model runs")
    require_control(b, a, changed)
    ta = torch.load(root / first / "tensors.pt", weights_only=True)
    tb = torch.load(root / second / "tensors.pt", weights_only=True)
    result = {
        "changed_factor": changed,
        "first": first,
        "second": second,
        "controls_verified": True,
        "backends": {},
    }
    for backend in ta:
        comparisons = {}
        for mode in ("whole", "chunk"):
            comparisons[mode] = {
                "logits": metrics(tb[backend][mode]["logits"], ta[backend][mode]["logits"]),
                "tensors": {
                    k: difference(v, ta[backend][mode][k]) for k, v in tb[backend][mode].items()
                },
                "layers": {
                    k: difference(v, ta[backend][f"{mode}_layers"][k])
                    for k, v in tb[backend][f"{mode}_layers"].items()
                },
            }
        result["backends"][backend] = comparisons
    return result


def run(args):
    root = args.root.resolve()
    controls = json.loads((root / "environment-controls.json").read_text())
    runs = root / "runs"
    runs.mkdir(exist_ok=False)
    report = {
        "status": "RUNNING",
        "scope": "Three trained KDA/dense layers, TP1 BF16 RTX 3070, 134 inputs, 20 selected rows",
        "official_full_model_acceptance": "NOT_RUN",
        "jobs": [],
        "comparisons": {},
        "limits": [
            "Torch package and bundled binaries are the Torch factor; eager only, not torch.compile",
            "Triton versions are separately compared; mixed package combinations are controlled diagnostics, not deployment recommendations",
            "No DSA/MoE/TP or full-model 18.60 acceptance",
        ],
    }
    script = Path(__file__).resolve()
    shutil_path = root / "executed-glm_version_control.py"
    shutil_path.write_bytes(script.read_bytes())
    try:
        for tri in ("3.7.1", "3.8.0"):
            for tv in ("2.13.0", "2.14.0"):
                label = f"torch-{tv}_triton-{tri}"
                env = dict(os.environ)
                env.update(
                    {
                        "PYTHONHASHSEED": "0",
                        "PYTHONDONTWRITEBYTECODE": "1",
                        "FLA_CACHE_RESULTS": "1",
                        "TRITON_CACHE_DIR": str(root / f"cache-triton-{tri}"),
                        "PYTHONPATH": ":".join(
                            [
                                controls[tv]["overlay"],
                                controls["triton-" + tri]["overlay"],
                                str(script.parent),
                                str(script.parents[1] / "python"),
                                str(args.dependencies),
                            ]
                        ),
                    }
                )
                command = [
                    str(args.python),
                    str(script),
                    "--worker",
                    "--model",
                    str(args.model.resolve()),
                    "--output",
                    str(runs / label),
                    "--torch-version",
                    tv,
                    "--triton-version",
                    tri,
                    "--sglang-source",
                    str(args.sglang_source),
                    "--fla-source",
                    str(args.fla_source),
                ]
                print("running " + label, flush=True)
                with (runs / f"{label}.log").open("w") as log:
                    process = subprocess.run(
                        command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=300
                    )
                job = {"label": label, "command": command, "exit_code": process.returncode}
                report["jobs"].append(job)
                (root / "report.json").write_text(json.dumps(report, indent=2) + "\n")
                if process.returncode:
                    raise RuntimeError(f"Case failed: {label}; no automatic retry")
        for tri in ("3.7.1", "3.8.0"):
            name = "torch_change_fixed_triton_" + tri
            report["comparisons"][name] = compare_pair(
                runs, f"torch-2.13.0_triton-{tri}", f"torch-2.14.0_triton-{tri}", "torch"
            )
        for tv in ("2.13.0", "2.14.0"):
            name = "triton_change_fixed_torch_" + tv
            report["comparisons"][name] = compare_pair(
                runs, f"torch-{tv}_triton-3.7.1", f"torch-{tv}_triton-3.8.0", "triton"
            )
        report["status"] = "DIAGNOSTIC_COMPLETE_CONTROLS_VERIFIED"
    except Exception as error:
        report["status"] = "FAILED_OR_UNCONTROLLED"
        report["error"] = repr(error)
        raise
    finally:
        (root / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument(
        "--base-site",
        type=Path,
        default=Path("/home/tpy/miniconda3/envs/sglang/lib/python3.12/site-packages"),
    )
    parser.add_argument(
        "--newer-site",
        type=Path,
        default=Path("/home/tpy/miniconda3/envs/mini-sglang/lib/python3.12/site-packages"),
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--torch-version")
    parser.add_argument("--triton-version")
    parser.add_argument(
        "--python", type=Path, default=Path("/home/tpy/miniconda3/envs/sglang/bin/python3.12")
    )
    parser.add_argument(
        "--dependencies",
        type=Path,
        default=Path("/home/tpy/reps/mini-sglang/artifacts/glm/sglang-mini-deps"),
    )
    parser.add_argument("--sglang-source", type=Path, default=Path("/home/tpy/reps/sglang"))
    parser.add_argument(
        "--fla-source",
        type=Path,
        default=Path("/home/tpy/miniconda3/envs/mini-sglang/lib/python3.12/site-packages/fla"),
    )
    args = parser.parse_args()
    if args.worker:
        worker(args)
    else:
        if args.root is None:
            parser.error("--root is required")
        if not args.root.exists():
            prepare_controls(args.root, args.base_site, args.newer_site)
        if not args.prepare_only:
            run(args)
