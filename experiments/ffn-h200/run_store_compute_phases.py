"""Reproduce SM86 stage-clock/store-overlap and empty-asm-constraint controls.

Python standard library only. Builds locally, never launches a cloud task.
Control-field decoding follows the pinned CuAssembler definitions documented in
third_party/cuassembler/README.md; no third-party assembler code is imported.
Only adds an EARLIER wait to an existing read dependency: no wait is removed.
"""

import argparse
import hashlib
import json
import random
import re
import statistics
import struct
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIELDS = [
    "issued_cycles",
    "tail_cycles",
    "total_cycles",
    "compute_a",
    "store_a",
    "compute_b",
    "compute_a_again",
    "store_b",
    "trace_accounting",
]


def run(command, timeout=90):
    r = subprocess.run(list(map(str, command)), text=True, capture_output=True, timeout=timeout)
    if r.returncode:
        raise RuntimeError(f"{command}\n{r.stdout}\n{r.stderr}")
    return r.stdout, r.stderr


def sections(blob):
    assert blob[:6] == b"\x7fELF\x02\x01"
    off = struct.unpack_from("<Q", blob, 40)[0]
    stride, count, ni = struct.unpack_from("<HHH", blob, 58)
    headers = [struct.unpack_from("<IIQQQQIIQQ", blob, off + i * stride) for i in range(count)]
    names = blob[headers[ni][4] : headers[ni][4] + headers[ni][5]]
    return {names[h[0] :].split(b"\0")[0].decode(): h for h in headers}


def decode(cubin, sass):
    blob = Path(cubin).read_bytes()
    headers = sections(blob)
    result = {}
    for part in re.split(r"//-+ \.text\.", sass)[1:]:
        name = part.split()[0]
        section = headers[".text." + name]
        instructions = []
        for pc, text in re.findall(r"/\*([0-9a-f]+)\*/\s*(.*?);", part):
            pc = int(pc, 16)
            raw = int.from_bytes(blob[section[4] + pc : section[4] + pc + 16], "little")
            control = (raw >> 105) & 0x1FFFF
            instructions.append(
                {
                    "pc": pc,
                    "text": text.strip(),
                    "wait": control >> 11,
                    "read": (control >> 8) & 7,
                    "write": (control >> 5) & 7,
                    "stall": control & 15,
                }
            )
        result[name] = instructions
    return result


def early_wait(cubin, decoded, output):
    original = Path(cubin).read_bytes()
    blob = bytearray(original)
    headers = sections(blob)
    changes = []
    for name, code in decoded.items():
        if not name.startswith("live_"):
            continue
        stores = [i for i, x in enumerate(code) if "STG.E " in x["text"]]
        assert len(stores) >= 17
        last = code[stores[15]]
        barrier = last["read"]
        assert barrier < 6
        # Must target the instruction immediately following the last A store.
        target = code[stores[15] + 1]
        assert target["pc"] == last["pc"] + 16 and not target["text"].startswith("@")
        offset = headers[".text." + name][4] + target["pc"]
        value = int.from_bytes(blob[offset : offset + 16], "little")
        bit = 1 << (105 + 11 + barrier)
        assert not value & bit
        blob[offset : offset + 16] = (value | bit).to_bytes(16, "little")
        changes.append({"kernel": name, "store": last, "target": target, "read_barrier": barrier})
    assert len(changes) == 4
    changed = [i for i, (a, b) in enumerate(zip(original, blob)) if a != b]
    assert len(changed) == 4  # One wait-mask bit per kernel, same length/registers/opcodes.
    Path(output).write_bytes(blob)
    return {
        "changes": changes,
        "changed_bytes": changed,
        "original_sha256": hashlib.sha256(original).hexdigest(),
        "patched_sha256": hashlib.sha256(blob).hexdigest(),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--rounds", type=int, default=1024)
    ap.add_argument("--samples", type=int, default=21)
    ap.add_argument("--repeat", type=int, default=1)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    root = a.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    source = HERE / "store_compute_phases.cu"
    nvcc = "/usr/local/cuda/bin/nvcc"
    nvdisasm = "/usr/local/cuda/bin/nvdisasm"
    cubin = root / "probe.cubin"
    exe = root / "run"
    commands = [
        [
            nvcc,
            "-O3",
            "-std=c++17",
            "-lineinfo",
            "-arch=sm_86",
            "-DPROBE_DEVICE",
            "-cubin",
            "-Xptxas=-v",
            source,
            "-o",
            cubin,
        ],
        [nvcc, "-O3", "-std=c++17", source, "-lcuda", "-o", exe],
    ]
    for i, cmd in enumerate(commands):
        out, err = run(cmd)
        (root / f"build-{i}.log").write_text(out + err)
    sass, _ = run([nvdisasm, "-c", cubin])
    (root / "probe.sass").write_text(sass)
    decoded = decode(cubin, sass)
    (root / "controls.json").write_text(json.dumps(decoded, indent=2))
    patch = early_wait(cubin, decoded, root / "early.cubin")
    (root / "early-wait.json").write_text(json.dumps(patch, indent=2))
    original = cubin.read_bytes()
    headers = sections(original)
    comparisons = {}
    for kind in ("fma", "mma"):
        for mode in ("plain", "trace"):
            x, y = [headers[f".text.{prefix}_{kind}_{mode}"] for prefix in ("phase", "guard")]
            comparisons[kind + "_" + mode] = (
                original[x[4] : x[4] + x[5]] == original[y[4] : y[4] + y[5]]
            )
    (root / "asm-constraints.json").write_text(json.dumps(comparisons, indent=2))
    (root / "source.cu").write_bytes(source.read_bytes())
    (root / "commands.json").write_text(
        json.dumps([[str(x) for x in cmd] for cmd in commands], indent=2)
    )
    steps = [0, 1, 2, 4, 8, 16, 32, 128, 512] if not a.quick else [0, 8, 128]
    configs = []
    for prefix in ("phase", "guard", "live"):
        for kind in ("fma", "mma"):
            for trace in ("plain", "trace"):
                for n in steps:
                    # For each fixed kernel, masks use the exact same code.
                    for mask in (0, 0xFFFF, 0x10000, 0x1FFFF):
                        configs.append((cubin, f"{prefix}_{kind}_{trace}", n, mask))
    for kind in ("fma", "mma"):
        for trace in ("plain", "trace"):
            for n in steps:
                for mask in (0, 0xFFFF, 0x1FFFF):
                    configs.append((root / "early.cubin", f"live_{kind}_{trace}", n, mask))
    # Short volume sweep, all using one kernel binary.
    for n in (0, 4, 128):
        for mask in (1, 15):
            configs.append((cubin, "live_mma_plain", n, mask))
    records = []
    for repeat in range(a.repeat):
        random.Random(733 + repeat).shuffle(configs)
        with (root / f"raw-{repeat + 1:02d}.jsonl").open("w") as logfile:
            for i, (binary, kernel, n, mask) in enumerate(configs):
                stdout, stderr = run(
                    [exe, binary, kernel, a.rounds, n, 16, a.samples, hex(mask)], timeout=45
                )
                record = json.loads(stdout)
                record.update(binary=binary.name, repeat=repeat)
                record["median"] = {
                    k: statistics.median(row[j] for row in record["samples"])
                    / (1 if k == "tail_cycles" else a.rounds)
                    for j, k in enumerate(FIELDS)
                }
                record["p10_total"] = sorted(row[2] / a.rounds for row in record["samples"])[
                    a.samples // 10
                ]
                record["p90_total"] = sorted(row[2] / a.rounds for row in record["samples"])[
                    a.samples * 9 // 10
                ]
                record["event_us_median"] = statistics.median(record["event_us"])
                records.append(record)
                logfile.write(json.dumps(record) + "\n")
                logfile.flush()
                if i % 20 == 0:
                    print(
                        f"pass {repeat + 1}: {i + 1}/{len(configs)} {kernel} B={n} mask={mask:#x}",
                        flush=True,
                    )
    (root / "summary.json").write_text(
        json.dumps(
            {"fields": FIELDS, "records": records, "asm_constraints_identical": comparisons}, indent=2
        )
    )
    print(f"PASS {len(records)} configurations: {root}", flush=True)


if __name__ == "__main__":
    main()
