"""Replay identical trained KDA inputs, then replace one operator at a time.

Mini and SGLang stay in separate original Python environments. CPU tensors cross
the process boundary; no SGLang code is copied or patched. This is a TP1 numeric
diagnostic, not a serving backend, benchmark, or full-model acceptance test.
"""

import argparse
import hashlib
import json
import os
import select
import shutil
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from glm_artifact import checkpoint_identity, runtime_identity
from glm_prefix_compare import metrics
from glm_prefix_repeat_check import source_identity

PREFIX = "MINISGL_OPERATOR_REPLY "
VARIANTS = {
    "baseline": (False, False, False),
    "beta_fp32": (True, False, False),
    "sglang_norm": (False, False, True),
    "sglang_kda": (False, True, False),
    "beta_fp32_sglang_norm": (True, False, True),
    "beta_fp32_sglang_kda": (True, True, False),
    "beta_fp32_sglang_kda_norm": (True, True, True),
}


def difference(actual, expected):
    if actual.shape != expected.shape:
        raise ValueError("Operator shape changed")
    if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
        raise ValueError("Operator is not finite")
    delta = (actual.double() - expected.double()).abs()
    return {
        "shape": list(actual.shape),
        "actual_dtype": str(actual.dtype),
        "expected_dtype": str(expected.dtype),
        "max_abs": float(delta.max()) if delta.numel() else 0.0,
        "mean_abs": float(delta.mean()) if delta.numel() else 0.0,
        "different_elements": int(torch.count_nonzero(delta)),
        "exact_equal": actual.dtype == expected.dtype and torch.equal(actual, expected),
        "bitwise_equal": actual.dtype == expected.dtype
        and torch.equal(
            actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
        ),
    }


@torch.inference_mode()
def worker():
    from sglang.kernels.ops.attention.fla.fused_norm_gate import rms_norm_gated
    from sglang.kernels.ops.attention.fla.kda import chunk_kda

    def reply(value):
        print(PREFIX + json.dumps(value), flush=True)

    reply({"ready": True, "runtime": runtime_identity(torch)})
    for line in sys.stdin:
        command = json.loads(line)
        if command.get("stop"):
            return
        payload = torch.load(command["input"], weights_only=True, map_location="cpu")
        tensors = {key: value.cuda() for key, value in payload["tensors"].items()}
        if payload["kind"] == "kda":
            # Mini is [H,K,V]; SGLang's indexed in-place pool is [slot,H,V,K].
            state = tensors["state"].transpose(-1, -2).unsqueeze(0).contiguous()
            indices = torch.zeros(1, dtype=torch.int64, device="cuda")
            bounds = torch.tensor([0, len(tensors["q"])], dtype=torch.int64, device="cuda")
            output = chunk_kda(
                q=tensors["q"][None],
                k=tensors["k"][None],
                v=tensors["v"][None].clone(),  # SGLang reuses V for output storage.
                g=tensors["g"][None],
                beta=tensors["beta"][None],
                initial_state=state,
                initial_state_indices=indices,
                cu_seqlens=bounds,
                use_qk_l2norm_in_kernel=True,
                lower_bound=payload["lower_bound"],
            )
            result = {
                "output": output[0].cpu(),
                "state": state[0].transpose(-1, -2).contiguous().cpu(),
            }
        elif payload["kind"] == "norm":
            result = {
                "output": rms_norm_gated(
                    tensors["x"],
                    tensors["gate"],
                    tensors["weight"],
                    None,
                    activation="sigmoid",
                    eps=payload["eps"],
                ).cpu()
            }
        else:
            raise ValueError(f"Unknown operator: {payload['kind']}")
        torch.save(result, command["output"])
        reply({"completed": command["output"]})


class OperatorWorker:
    def __init__(self, args, root):
        self.directory = root / "rpc"
        self.directory.mkdir()
        self.log = (root / "sglang-operator-worker.log").open("w")
        env = dict(os.environ)
        env["PYTHONPATH"] = str(args.sglang_source / "python") + ":" + str(Path(__file__).parent)
        self.process = subprocess.Popen(
            [str(args.sglang_python), str(Path(__file__).resolve()), "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            bufsize=1,
            env=env,
        )
        self.timeout = args.operator_timeout
        self.counter = 0
        try:
            self.runtime = self.receive()["runtime"]
        except Exception:
            self.close()
            raise

    def receive(self):
        deadline = time.monotonic() + self.timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([self.process.stdout], [], [], remaining)[0]:
                raise TimeoutError("SGLang operator worker timed out; see worker log")
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError("SGLang operator worker exited; see worker log")
            if line.startswith(PREFIX):
                return json.loads(line[len(PREFIX) :])
            self.log.write(line)
            self.log.flush()

    def __call__(self, payload):
        number = self.counter
        self.counter += 1
        before = self.directory / f"input-{number:04d}.pt"
        after = self.directory / f"output-{number:04d}.pt"
        torch.save(payload, before)
        self.process.stdin.write(json.dumps({"input": str(before), "output": str(after)}) + "\n")
        self.process.stdin.flush()
        reply = self.receive()
        if reply["completed"] != str(after):
            raise RuntimeError("Operator reply did not match request")
        return torch.load(after, weights_only=True, map_location="cpu")

    def close(self):
        if self.process.poll() is None:
            try:
                self.process.stdin.write('{"stop": true}\n')
                self.process.stdin.flush()
            except BrokenPipeError:
                pass  # The worker's original failure must remain the reported error.
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=10)
        self.log.close()


def cpu_tensors(**tensors):
    return {key: value.detach().cpu().clone() for key, value in tensors.items()}


@contextmanager
def operators(variant, worker_instance, config, captures):
    from minisgl.layers import glm_ops as ops

    beta_fp32, replace_kda, replace_norm = VARIANTS[variant]
    original = (ops.kda_beta, ops.kda, ops.gated_rms)

    def beta(logits, dtype):
        return logits.float().sigmoid() if beta_fp32 else original[0](logits, dtype)

    def kda(q, k, v, g, beta, state, native=False):
        payload = {
            "kind": "kda",
            "lower_bound": config.linear_lower_bound,
            "tensors": cpu_tensors(q=q, k=k, v=v, g=g, beta=beta, state=state),
        }
        if replace_kda:
            result = worker_instance(payload)
            state.copy_(result["state"].to(state.device))
            output = result["output"].to(q.device)
        else:
            output = original[1](q, k, v, g, beta, state, native)
        if captures is not None:
            captures.append({**payload, "expected": cpu_tensors(output=output, state=state)})
        return output

    def norm(x, weight, gate, eps):
        payload = {
            "kind": "norm",
            "eps": eps,
            "tensors": cpu_tensors(x=x, weight=weight, gate=gate),
        }
        if replace_norm:
            output = worker_instance(payload)["output"].to(x.device)
        else:
            output = original[2](x, weight, gate, eps)
        if captures is not None:
            captures.append({**payload, "expected": cpu_tensors(output=output)})
        return output

    ops.kda_beta, ops.kda, ops.gated_rms = beta, kda, norm
    try:
        yield
    finally:
        ops.kda_beta, ops.kda, ops.gated_rms = original


def load_oracle(root, identity, ids, config_sha256=None):
    result = {}
    for mode in ("whole", "chunk"):
        metadata = json.loads((root / f"sglang-{mode}-a.json").read_text())
        if metadata["checkpoint_identity"] != identity or metadata["prompts"] != [ids]:
            raise ValueError("Oracle weights or inputs differ")
        if config_sha256 is not None and metadata["config_sha256"] != config_sha256:
            raise ValueError("Oracle configuration differs")
        data = torch.load(root / f"sglang-{mode}-a/teacher.pt", weights_only=True)
        if data["prompts"] != [ids]:
            raise ValueError("Oracle tensor input differs")
        result[mode] = data["logits"][0]
    return result


@torch.inference_mode()
def main(args):
    from glm_tp_check import evaluate
    from minisgl.models.glm5_flash import Glm5FlashForCausalLM
    from minisgl.models.glm_config import GlmConfig
    from minisgl.models.glm_weight import load_glm_weights

    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    repository = Path(__file__).resolve().parent.parent
    sources, patch = source_identity(repository, args.sglang_source)
    (root / "sglang-python.patch").write_bytes(patch)
    snapshots = root / "sources"
    snapshots.mkdir()
    for path in (
        Path(__file__),
        repository / "python/minisgl/layers/glm_ops.py",
        repository / "python/minisgl/models/glm5_flash.py",
    ):
        shutil.copy2(path, snapshots / path.name)
    identity = checkpoint_identity(args.model)
    fixture = json.loads((args.model / "diagnostic.json").read_text())
    ids = torch.tensor(fixture["input_ids"])
    config = GlmConfig.from_hf(json.loads((args.model / "config.json").read_text()))
    if config.num_layers != 3 or config.dsa_layers or config.vocab_size != 20:
        raise ValueError("Only the trained three-KDA-layer diagnostic is supported")
    config_sha256 = hashlib.sha256((args.model / "config.json").read_bytes()).hexdigest()
    oracle = load_oracle(args.oracle, identity, ids.tolist(), config_sha256)
    oracle_report = json.loads((args.oracle / "report.json").read_text())
    if (
        sources["sglang_source_sha256"]
        != oracle_report["manifest"]["sources_before"]["sglang_source_sha256"]
    ):
        raise ValueError("SGLang operator source differs from the saved oracle")
    old_mini = torch.load(args.oracle / "mini-native-a/native.pt", weights_only=True)
    torch.manual_seed(0)
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("meta"):
        model = Glm5FlashForCausalLM(config, 0, 1)
    load_glm_weights(model, args.model, "cuda")
    report = {
        "status": "RUNNING_DIAGNOSTIC",
        "scope": fixture["scope"],
        "checkpoint_identity": identity,
        "config_sha256": config_sha256,
        "input_ids": ids.tolist(),
        "vocabulary_rows": fixture["vocabulary_rows"],
        "runtime_mini": runtime_identity(torch),
        "sources_before": sources,
        "variants": {},
        "isolated_operators": [],
        "limits": [
            "Three trained KDA layers, 20-row conditional distribution; no DSA/MoE/TP",
            "SGLang operators use original SGLang Torch/Triton environment",
            "KDA replacement receives the same Mini-activated gate; projection and gate activation unchanged",
            "Operator state layouts transposed explicitly; no serving or prefix-cache test",
            "Does not explain or accept the full-model 18.6015625 failure",
        ],
    }
    worker_instance = OperatorWorker(args, root)
    report["runtime_sglang_operator"] = worker_instance.runtime
    trace = []
    handles = [
        layer.register_forward_hook(
            lambda _m, _a, out, index=index: trace.append((index, out.detach().cpu().clone()))
        )
        for index, layer in enumerate(model.model.layers)
    ]
    baseline = None
    baseline_captures = {}
    try:
        for variant in VARIANTS:
            tensors = {}
            captures = {} if variant == "baseline" else None
            for mode, counts in (("whole", [len(ids)]), ("chunk", [64, 64, 6])):
                trace.clear()
                records = [] if captures is not None else None
                with operators(variant, worker_instance, config, records):
                    tensors[mode] = evaluate(model, ids, counts, "native")
                tensors[f"{mode}_layers"] = {
                    f"model.layers.{index}": torch.cat([x for i, x in trace if i == index])
                    for index in range(config.num_layers)
                }
                if captures is not None:
                    captures[mode] = records
            torch.save(tensors, root / f"{variant}.pt")
            if variant == "baseline":
                checks = {}
                for mode, old_mode in (("whole", "whole"), ("chunk", "chunked")):
                    checks[mode] = {
                        key: difference(value, old_mini[old_mode][key])
                        for key, value in tensors[mode].items()
                    }
                    checks[mode].update(
                        {
                            key: difference(value, old_mini[f"{old_mode}_layers"][key])
                            for key, value in tensors[f"{mode}_layers"].items()
                        }
                    )
                if not all(x["bitwise_equal"] for v in checks.values() for x in v.values()):
                    raise RuntimeError("Refactored baseline differs from saved native run")
                report["baseline_vs_saved_native"] = checks
                baseline = tensors
                baseline_captures = captures
                torch.save(captures, root / "baseline-operator-inputs.pt")
            result = {
                "changes": dict(zip(("beta_fp32", "sglang_kda", "sglang_norm"), VARIANTS[variant])),
                "whole_vs_chunk": metrics(tensors["whole"]["logits"], tensors["chunk"]["logits"]),
            }
            for mode in ("whole", "chunk"):
                result[f"{mode}_vs_sglang"] = metrics(tensors[mode]["logits"], oracle[mode])
                result[f"{mode}_vs_baseline"] = {
                    key: difference(value, baseline[mode][key])
                    for key, value in tensors[mode].items()
                }
            report["variants"][variant] = result
            (root / "report.json").write_text(json.dumps(report, indent=2) + "\n")
            print(
                json.dumps(
                    {
                        "variant": variant,
                        "whole_max": result["whole_vs_sglang"]["raw_max_abs"],
                        "whole_top1": result["whole_vs_sglang"]["top1_match_count"],
                        "chunk_max": result["chunk_vs_sglang"]["raw_max_abs"],
                    }
                ),
                flush=True,
            )
        for mode, records in baseline_captures.items():
            for number, record in enumerate(records):
                output = worker_instance(
                    {key: value for key, value in record.items() if key != "expected"}
                )
                report["isolated_operators"].append(
                    {
                        "mode": mode,
                        "number": number,
                        "kind": record["kind"],
                        "input_shapes_dtypes": {
                            key: {"shape": list(value.shape), "dtype": str(value.dtype)}
                            for key, value in record["tensors"].items()
                        },
                        "differences": {
                            key: difference(value, record["expected"][key])
                            for key, value in output.items()
                        },
                    }
                )
        after, _ = source_identity(repository, args.sglang_source)
        report["sources_after"] = after
        if after != sources:
            raise RuntimeError("Sources changed during operator experiment")
        report["status"] = "DIAGNOSTIC_COMPLETE_NOT_OFFICIAL_ACCEPTANCE"
    except Exception as error:
        report["status"] = "FAILED_DIAGNOSTIC"
        report["error"] = repr(error)
        raise
    finally:
        for handle in handles:
            handle.remove()
        worker_instance.close()
        (root / "report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--oracle", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--sglang-source", type=Path, default=Path("/home/tpy/reps/sglang"))
    parser.add_argument(
        "--sglang-python", type=Path, default=Path("/home/tpy/miniconda3/envs/sglang/bin/python")
    )
    parser.add_argument("--operator-timeout", type=int, default=180)
    arguments = parser.parse_args()
    if arguments.worker:
        worker()
    else:
        if any(getattr(arguments, key) is None for key in ("model", "oracle", "output")):
            parser.error("--model, --oracle and --output are required")
        main(arguments)
