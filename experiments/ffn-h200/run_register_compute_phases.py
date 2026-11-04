"""SM86 shared-load / scale-exp / independent MMA / final-use experiment.

Original and early-completion controls differ ONLY in dependency wait bits.
No required wait is removed. Timing clocks are not themselves completion fences.
"""

import argparse
import hashlib
import json
import random
import statistics
from pathlib import Path

from run_store_compute_phases import decode, run, sections


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=21)
    ap.add_argument("--rounds", type=int, default=1024)
    a = ap.parse_args()
    p = a.output.resolve()
    p.mkdir(parents=True, exist_ok=True)
    src = Path(__file__).with_name("register_compute_phases.cu")
    commands = [
        [
            "/usr/local/cuda/bin/nvcc",
            "-O3",
            "-std=c++17",
            "-lineinfo",
            "-arch=sm_86",
            "-DPROBE_DEVICE",
            "-cubin",
            "-Xptxas=-v",
            src,
            "-o",
            p / "probe.cubin",
        ],
        ["/usr/local/cuda/bin/nvcc", "-O3", "-std=c++17", src, "-lcuda", "-o", p / "run"],
    ]
    for i, c in enumerate(commands):
        out, err = run(c)
        (p / f"build-{i}.log").write_text(out + err)
    (p / "source.cu").write_bytes(src.read_bytes())
    (p / "commands.json").write_text(json.dumps([[str(x) for x in c] for c in commands], indent=2))
    text, _ = run(["/usr/local/cuda/bin/nvdisasm", "-c", p / "probe.cubin"])
    (p / "probe.sass").write_text(text)
    d = decode(p / "probe.cubin", text)
    (p / "controls.json").write_text(json.dumps(d, indent=2))
    original = (p / "probe.cubin").read_bytes()
    ss = sections(original)
    manifest = {}
    for mode, ops in [
        ("s2r-early", ["LDS"]),
        ("sfu-early", ["MUFU.EX2"]),
        ("both-early", ["LDS", "MUFU.EX2"]),
    ]:
        b = bytearray(original)
        changes = []
        for name, code in d.items():
            for op in ops:
                i = next(i for i, x in enumerate(code) if x["text"].startswith(op + " "))
                producer = code[i]
                w = producer["write"]
                assert w < 6
                # Use a non-predicated instruction on which an added wait was
                # independently verified to take effect on SM86. In the plain
                # kernel, the immediately following MOV / predicated BRA gave
                # no timing or scoreboard change. Keep that failed control in
                # the evidence; do not interpret it as zero producer latency.
                target = next(x for x in code[i + 1 :] if x["text"].startswith(("IMAD.", "CS2R ")))
                assert target["pc"] - producer["pc"] <= 32
                offset = ss[".text." + name][4] + target["pc"]
                value = int.from_bytes(b[offset : offset + 16], "little")
                bit = 1 << (105 + 11 + w)
                assert not value & bit
                b[offset : offset + 16] = (value | bit).to_bytes(16, "little")
                changes.append(
                    {
                        "kernel": name,
                        "producer": producer,
                        "target": target,
                        "write_barrier": w,
                        "condition": (
                            "steps > 0 (the B=0 branch skips this target)"
                            if name == "compute_plain" and op == "MUFU.EX2"
                            else "every iteration"
                        ),
                    }
                )
        assert sum(x != y for x, y in zip(b, original)) == len(changes)
        (p / (mode + ".cubin")).write_bytes(b)
        manifest[mode] = {"changes": changes, "sha256": hashlib.sha256(b).hexdigest()}
    (p / "patches.json").write_text(json.dumps(manifest, indent=2))
    configs = [
        (binary, kernel, n)
        for binary in ["probe", "s2r-early", "sfu-early", "both-early"]
        for kernel in ["compute_plain", "compute_trace"]
        for n in [0, 1, 2, 4, 8, 32, 128, 512]
    ]
    random.Random(734).shuffle(configs)
    rows = []
    with (p / "raw.jsonl").open("w") as f:
        for i, (binary, kernel, n) in enumerate(configs):
            row = json.loads(
                run(
                    [p / "run", p / (binary + ".cubin"), kernel, a.rounds, n, a.samples], timeout=45
                )[0]
            )
            row["binary"] = binary
            row["median"] = [
                statistics.median(s[j] for s in row["samples"]) / (1 if j == 1 else a.rounds)
                for j in range(9)
            ]
            row["p10_total"] = sorted(s[2] / a.rounds for s in row["samples"])[a.samples // 10]
            row["p90_total"] = sorted(s[2] / a.rounds for s in row["samples"])[a.samples * 9 // 10]
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()
            if i % 16 == 0:
                print(i + 1, len(configs), binary, kernel, n, flush=True)
    (p / "summary.json").write_text(json.dumps(rows, indent=2))
    print("PASS", len(rows), "configurations", flush=True)


if __name__ == "__main__":
    main()
