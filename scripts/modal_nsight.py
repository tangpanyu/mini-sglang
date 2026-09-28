"""Probe Nsight CUDA tracing and hardware counters on real H100 and H200.

CPU image build installs tools and compiles one SM90 kernel. GPU functions
only run the probe and read its reports; no GLM weights or performance sweep.
"""

import json
import time
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("minisgl-nsight-support")
reports = modal.Volume.from_name("minisgl-glm53-reports")

PROBE = r"""
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
  fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(e)); return 2; } } while (0)
__global__ void probe_kernel(const float* x, float* y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = 2.0f * x[i] + 1.0f;
}
int main() {
  cudaDeviceProp prop;
  CHECK(cudaGetDeviceProperties(&prop, 0));
  printf("GPU=%s SM=%d%d\n", prop.name, prop.major, prop.minor);
  const int n = 1 << 20;
  std::vector<float> host(n);
  for (int i = 0; i < n; ++i) host[i] = float(i % 17);
  float *x, *y;
  CHECK(cudaMalloc(&x, n * sizeof(float)));
  CHECK(cudaMalloc(&y, n * sizeof(float)));
  CHECK(cudaMemcpy(x, host.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  for (int j = 0; j < 3; ++j) probe_kernel<<<(n + 255) / 256, 256>>>(x, y, n);
  CHECK(cudaGetLastError());
  CHECK(cudaDeviceSynchronize());
  CHECK(cudaMemcpy(host.data(), y, n * sizeof(float), cudaMemcpyDeviceToHost));
  for (int i = 0; i < n; ++i) if (host[i] != 2.0f * float(i % 17) + 1.0f) return 3;
  CHECK(cudaFree(x));
  CHECK(cudaFree(y));
  puts("PROBE_OK");
  return 0;
}
"""


def build_probe():
    import glob
    import shutil
    import subprocess

    Path("/opt/nsight_probe.cu").write_text(PROBE)
    subprocess.run(
        [
            "nvcc",
            "-O2",
            "-lineinfo",
            "-arch=sm_90",
            "/opt/nsight_probe.cu",
            "-o",
            "/opt/nsight_probe",
        ],
        check=True,
    )
    for name, pattern in (
        ("ncu", "/opt/nvidia/nsight-compute/*/ncu"),
        ("nsys", "/opt/nvidia/nsight-systems/*/bin/nsys"),
    ):
        if not shutil.which(name):
            candidates = sorted(glob.glob(pattern))
            if not candidates:
                raise RuntimeError(f"Missing {name} after CPU tool installation")
            Path(f"/usr/local/bin/{name}").symlink_to(candidates[-1])
        subprocess.run([name, "--version"], check=True)


image = (
    modal.Image.from_registry("nvidia/cuda:13.0.0-devel-ubuntu24.04", add_python="3.12")
    .entrypoint([])
    .apt_install("sudo", "cuda-nsight-compute-13-0", "cuda-nsight-systems-13-0")
    .run_function(build_probe)
)


def command(argv, timeout=60):
    import subprocess

    try:
        result = subprocess.run(
            argv, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout
        )
        return {"argv": argv, "returncode": result.returncode, "output": result.stdout}
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or b""
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        return {"argv": argv, "returncode": -1, "output": output, "error": "timeout"}


def parse_counters(output, metrics):
    """NCU raw CSV is wide (one metric per column), with an extra units row."""
    import csv
    import io

    rows = list(csv.reader(io.StringIO(output)))
    for index, header in enumerate(rows):
        if not all(name in header for name in metrics):
            continue
        for row in rows[index + 1 :]:
            if len(row) != len(header):
                continue
            values = {name: row[header.index(name)] for name in metrics}
            try:
                if all(float(value.replace(",", "")) > 0 for value in values.values()):
                    return values
            except ValueError:
                continue  # units row or unavailable values
    return {}


@app.function(image=image, cpu=1, memory=2048, timeout=60, retries=0)
def prepare():
    return {name: command([name, "--version"]) for name in ("nsys", "ncu", "nvcc")}


def probe(requested):
    import os
    import sqlite3

    started = time.time()
    directory = Path("/reports/nsight", f"{int(started)}-{requested.replace('!', '-strict')}")
    directory.mkdir(parents=True)
    result = {
        "requested_gpu": requested,
        "uid": os.getuid(),
        "gpu": command(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,mig.mode.current",
                "--format=csv,noheader",
            ]
        ),
        "versions": {name: command([name, "--version"]) for name in ("nsys", "ncu", "nvcc")},
        "baseline": command(["/opt/nsight_probe"], 20),
    }
    for path, needle in (
        ("/proc/driver/nvidia/params", "Profiling"),
        ("/proc/self/status", "CapEff"),
    ):
        try:
            result[path] = [line for line in Path(path).read_text().splitlines() if needle in line]
        except OSError as exc:
            result[path] = str(exc)
    result["systems"] = command(
        [
            "nsys",
            "profile",
            "--trace=cuda,nvtx",
            "--sample=none",
            "--cpuctxsw=none",
            "--force-overwrite=true",
            f"--output={directory}/timeline",
            "/opt/nsight_probe",
        ]
    )
    if result["systems"]["returncode"]:
        result["systems_direct"] = result["systems"]
        result["systems"] = command(["sudo", "-n", *result["systems"]["argv"]], 30)
    systems_report = directory / "timeline.nsys-rep"
    if systems_report.exists():
        result["systems_stats"] = command(
            [
                "nsys",
                "stats",
                "--report=cuda_gpu_kern_sum,cuda_api_sum",
                "--format=csv",
                str(systems_report),
            ]
        )
    sqlite_path = directory / "timeline.sqlite"
    count = 0
    if sqlite_path.exists():
        with sqlite3.connect(sqlite_path) as connection:
            tables = {
                row[0]
                for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            if "CUPTI_ACTIVITY_KIND_KERNEL" in tables:
                count = connection.execute(
                    "SELECT count(*) FROM CUPTI_ACTIVITY_KIND_KERNEL"
                ).fetchone()[0]
    result["cuda_kernel_events"] = count
    result["systems_supported"] = (
        result["systems"]["returncode"] == 0
        and count == 3
        and "probe_kernel" in result.get("systems_stats", {}).get("output", "")
    )
    metrics = ["sm__cycles_elapsed.avg", "sm__inst_executed.sum"]
    result["compute"] = command(
        [
            "ncu",
            "--metrics",
            ",".join(metrics),
            "--kernel-name-base",
            "function",
            "--kernel-name",
            "probe_kernel",
            "--launch-count",
            "1",
            "--clock-control",
            "none",
            "--force-overwrite",
            "--export",
            str(directory / "kernel"),
            "/opt/nsight_probe",
        ]
    )
    if result["compute"]["returncode"]:
        result["compute_direct"] = result["compute"]
        result["compute"] = command(["sudo", "-n", *result["compute"]["argv"]], 30)
    compute_report = directory / "kernel.ncu-rep"
    collected = {}
    if compute_report.exists():
        result["compute_import"] = command(
            ["ncu", "--import", str(compute_report), "--page", "raw", "--csv"]
        )
        collected = parse_counters(result["compute_import"]["output"], metrics)
    result["hardware_counters"] = collected
    result["compute_supported"] = result["compute"]["returncode"] == 0 and all(
        name in collected and collected[name] not in (None, "", "n/a") for name in metrics
    )
    result["seconds"] = time.time() - started
    result["scope"] = (
        "CUDA timeline and two SM hardware counters; no CPU sampling or model benchmark"
    )
    result["artifacts"] = [
        str(p.relative_to("/reports")) for p in directory.iterdir() if p.is_file()
    ]
    (directory / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    reports.commit()
    print(json.dumps(result), flush=True)
    return result


@app.function(
    image=image,
    gpu="H100!",
    cpu=2,
    memory=4096,
    timeout=300,
    volumes={"/reports": reports},
    retries=0,
)
def h100():
    return probe("H100!")


@app.function(
    image=image,
    gpu="H200",
    cpu=2,
    memory=4096,
    timeout=300,
    volumes={"/reports": reports},
    retries=0,
)
def h200():
    return probe("H200")


@app.local_entrypoint()
def main():
    # A single reservation includes CPU image preparation and both short GPU
    # tasks. Failure retains it. The outer launch pre-reserves before building.
    ledger_path = ROOT / "artifacts/glm/modal-budget.json"
    ledger = json.loads(ledger_path.read_text())
    entry = ledger["runs"][-1]
    if entry["stage"] != "nsight-probe" or "finished" in entry:
        raise RuntimeError("Reserve the documented nsight-probe budget before image build")
    local = ROOT / "artifacts/glm/nsight"
    local.mkdir(parents=True, exist_ok=True)
    result = {"prepare": prepare.remote(), "gpus": []}
    for fn in (h100, h200):
        item = fn.remote()
        result["gpus"].append(item)
        (local / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        target = local / item["requested_gpu"].replace("!", "-strict")
        target.mkdir(exist_ok=True)
        for path in item["artifacts"]:
            with (target / Path(path).name).open("wb") as file:
                for chunk in reports.read_file(path):
                    file.write(chunk)
    entry["result"] = {"file": str(local / "result.json")}
    entry["finished"] = time.time()
    # Keep the small reservation as a conservative budget charge, not an invoice.
    ledger_path.write_text(json.dumps(ledger, indent=2) + "\n")
    print(
        json.dumps(
            {
                x["requested_gpu"]: {
                    k: x[k] for k in ("systems_supported", "compute_supported", "hardware_counters")
                }
                for x in result["gpus"]
            }
        )
    )
