"""Package unpatched descriptor/scale schedules and record real SASS for NCU.

The baseline's kernel text must match the previously validated build. Candidate
instructions and their controls are never rewritten by this preparation step.
"""
import argparse
import collections
import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

from patch_kstage_sass import parse
from patch_v10_scale_sass import elf_sections


def kernel_sections(path):
    raw = path.read_bytes()
    sections = {}
    for match in re.finditer(b"\x7fELF", raw):
        if not match.start():
            continue
        for name, sec in elf_sections(raw, match.start()):
            if name.startswith(".text._Z11gemm_kstage"):
                start = match.start() + sec[4]
                assert name not in sections
                sections[name] = raw[start:start + sec[5]]
    return sections


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--baseline", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    current, old = kernel_sections(args.source), kernel_sections(args.baseline)
    assert len(old) == 30 and len(current) == 36
    parity = {name: current.get(name) == data for name, data in old.items()}
    assert all(parity.values()), "Old control kernel changed"
    args.out.mkdir(parents=True, exist_ok=False)
    text = subprocess.check_output(["cuobjdump", "--dump-sass", str(args.source)], text=True)
    (args.out / "all.sass").write_text(text)
    functions = {name: body for name, body in re.findall(
        r"Function : (\S+)\n(.*?)(?=\n\s*Function :|\Z)", text, re.S)}
    records, reviews = [], []
    for mode in (11, 12, 13, 14):
        name = next(n.removeprefix(".text.") for n in current
                    if f"gemm_kstageILi2ELi3ELb0ELi{mode}E" in n)
        body = functions[name]
        (args.out / f"mode{mode}-raw.sass").write_text("Function : " + name + "\n" + body)
        ops = parse(body)
        qg = [pc for pc, op in ops.items() if op.startswith("QGMMA")]
        assert len(qg) == 16
        assert not any(op.startswith(("LDL", "STL")) for op in ops.values())
        windows = []
        previous_wait = -1
        for offset in range(0, len(qg), 4):
            group = qg[offset:offset + 4]
            assert "RZ, !UPT" in ops[group[0]] and "gsb0" in ops[group[-1]]
            wait = min(pc for pc, op in ops.items()
                       if pc > group[-1] and op.startswith("WARPGROUP.DEPBAR"))
            promotion = min(pc for pc, op in ops.items() if pc > wait and op.startswith("FFMA"))
            mul = [pc for pc, op in ops.items()
                   if previous_wait < pc < promotion and op.startswith("FMUL ")]
            assert len(mul) == 2
            windows.append({"qgmma_pcs": list(map(hex, group)), "q4_pc": hex(group[-1]),
                            "descriptor_registers": [re.search(r"gdesc\[(UR\d+)\]", ops[pc])[1] for pc in group],
                            "fmul_pcs": list(map(hex, mul)), "wait_pc": hex(wait),
                            "fmul_after_q4": all(pc > group[-1] for pc in mul),
                            "scale_loads": [{"pc": hex(pc), "sass": op} for pc, op in ops.items()
                                            if previous_wait < pc < promotion and op.startswith("LDS")]})
            previous_wait = wait
        loop_candidates = {}
        for pc, op in ops.items():
            target = re.search(r"\bBRA (0x[0-9a-f]+)", op)
            if not target:
                continue
            start = int(target[1], 16)
            if start >= pc or sum(start <= q <= pc for q in qg) != 8:
                continue
            selected = [v for k, v in ops.items() if start <= k <= pc]
            counts = collections.Counter(v.split()[0] for v in selected)
            if counts["FFMA"] != 128:
                continue
            key = tuple(q for q in qg if start <= q <= pc)
            candidate = {"start": hex(start), "end": hex(pc), "instructions": len(selected),
                         "opcode_counts": dict(counts)}
            # Out-of-line barrier retry blocks also branch backward. Select
            # the shortest range containing this group's eight QGMMAs.
            if key not in loop_candidates or len(selected) < loop_candidates[key]["instructions"]:
                loop_candidates[key] = candidate
        loops = sorted(loop_candidates.values(), key=lambda loop: int(loop["start"], 16))
        assert len(loops) == 2
        verified = [{"pc": hex(pc), "sass": op} for pc, op in ops.items()
                    if any(int(loop["start"], 16) <= pc <= int(loop["end"], 16) for loop in loops)]
        records.append({"chunks": 2, "stages": 3, "output_mode": mode, "function": name,
                        "instructions": [], "control_edits": [], "scale_windows": windows,
                        "verified_sass": verified})
        reviews.append({"variant": mode + 4, "output_mode": mode, "loops": loops, "waves": windows})
    raw = args.source.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    (args.out / "libgemm_kstage.so").write_bytes(raw)
    (args.out / "libgemm_kstage_original.so").write_bytes(raw)
    for name in ("gemm_kstage.cu", "gemm_kstage.h", "tile_order.h", "build.json", "command.json"):
        shutil.copy2(args.source.parent / name, args.out / name)
    manifest = {"source_sha256": digest, "result_sha256": digest, "kernels": records,
                "changed_bytes": 0, "compiler_generated_only": True,
                "all_other_bytes_identical": True, "tail_kernels_unchanged": True,
                "source_compile_path": str(args.source.parent.resolve()),
                "baseline_all_30_kernels_identical": True}
    (args.out / "patch.json").write_text(json.dumps(manifest, indent=2) + "\n")
    (args.out / "static-loop-review.json").write_text(json.dumps(reviews, indent=2) + "\n")
    (args.out / "baseline-code-parity.json").write_text(json.dumps(parity, indent=2) + "\n")
    print(json.dumps({"source_sha256": digest, "old_kernels_identical": len(parity),
                      "variants": [{"variant": r["variant"], "loops": [x["instructions"] for x in r["loops"]],
                                    "fmul_after_q4": [w["fmul_after_q4"] for w in r["waves"]]} for r in reviews]}))


if __name__ == "__main__":
    main()
