"""Hash-bound Q4-before-scale-use patch for the K128/K256 GEMM experiment.

Only full-K specializations used for timing are patched. Odd-K tail kernels
remain compiler-generated. Whole instructions move with their controls, except
one explicit VIADD stall extension preserving its latency to the next R2UR.
"""
import argparse
import collections
import json
import re
import shutil
import struct
import subprocess
from pathlib import Path

from patch_v10_scale_sass import elf_sections, sha

REVISIONS = {
    # V1 retained for reproducing the failed BF16 output-layout experiment.
    "16e744e5274bd867846eb60179fbfe672105a79cff38381dde837e077d576f34": {
        (1, 5): [(0x12f0, 3), (0x2c00, 3)],
        (1, 6): [(0x1310, 3), (0x2c20, 3)],
        (2, 3): [(0x1250, 3), (0x19a0, 3), (0x3200, 4), (0x3970, 3)],
    },
    "287c3aac7fb62dc4f0b10742699c7e9cd7972b6d4bae95102097b44c6bfe0659": {
        (1, 5): [(0x12f0, 3), (0x2be0, 3)],
        (1, 6): [(0x1310, 3), (0x2c00, 3)],
        (2, 3): [(0x1250, 3), (0x19a0, 3), (0x31e0, 4), (0x3950, 3)],
    },
}


def parse(text):
    return {int(pc, 16): op.strip() for pc, op in
            re.findall(r"/\*([0-9a-f]+)\*/\s+(.*?)\s*;", text)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    raw = args.source.read_bytes()
    assert sha(raw) in REVISIONS, "Unreviewed build: inspect SASS before adding its hash"
    changed = bytearray(raw)
    sections = []
    for m in re.finditer(b"\x7fELF", raw):
        if m.start():
            sections.extend((m.start(), name, sec) for name, sec in elf_sections(raw, m.start())
                            if name.startswith(".text._Z11gemm_kstage"))
    report, allowed, original_sass = [], set(), []
    for (chunks, stages), regions in REVISIONS[sha(raw)].items():
        matches = [(b, n, s) for b, n, s in sections
                   if f"gemm_kstageILi{chunks}ELi{stages}ELb0" in n]
        assert len(matches) == 1
        base, name, sec = matches[0]
        start, size = base + sec[4], sec[5]
        function = name.removeprefix(".text.")
        sass = subprocess.check_output(["cuobjdump", "--dump-sass", "--function", function,
                                        str(args.source)], text=True)
        original_sass.append(sass)
        ops, mapping, control_edits = parse(sass), [], []
        moved = {pc + i * 16 for pc, count in regions for i in range(count)}
        for pc, count in regions:
            span = [ops[pc + i * 16] for i in range(count)]
            assert all(x.startswith("FMUL ") for x in span[:2])
            assert span[-1].startswith("QGMMA.64x128x32") and "R24, gsb0" in span[-1]
            scale_regs = {int(r) for op in span[:2] for r in re.findall(r"\bR(\d+)\b", op)}
            assert scale_regs.isdisjoint(range(24, 88))
            if count == 4:
                # Reuses R6 after FMUL; preserve that ordering. Q4 reads only
                # UR20..UR23 and R24..R87, so it can precede all three.
                assert span[2] == "VIADD R6, R155, UR7"
            high = struct.unpack_from("<QQ", raw, start + pc + (count - 1) * 16)[1]
            cc = (high >> 41) & 0x1ffff
            assert (cc >> 11) == 0 and ((cc >> 5) & 7) == 7 and ((cc >> 8) & 7) == 7
            order = [count - 1, *range(count - 1)]
            for new_i, old_i in enumerate(order):
                new_pc, old_pc = pc + 16 * new_i, pc + 16 * old_i
                encoded = raw[start + old_pc:start + old_pc + 16]
                changed[start + new_pc:start + new_pc + 16] = encoded
                allowed.update(range(start + new_pc, start + new_pc + 16))
                mapping.append({"from_pc": hex(old_pc), "to_pc": hex(new_pc),
                                    "encoding": encoded.hex(), "sass": ops[old_pc]})
            if count == 4:
                assert ops[pc + count*16] == "R2UR UR20, R6"
                # Originally VIADD(stall=1), Q4(stall=4), R2UR. Moving Q4 away
                # would reduce the VIADD -> R2UR spacing from 5 to 1 cycles.
                # Keep the original 5-cycle spacing explicitly on VIADD.
                location = start + pc + (count - 1)*16
                old_hi = struct.unpack_from("<Q", changed, location + 8)[0]
                vi_stall = (old_hi >> 41) & 15
                q_stall = cc & 15
                assert vi_stall == 1 and q_stall == 4
                new_hi = (old_hi & ~(15 << 41)) | ((vi_stall + q_stall) << 41)
                struct.pack_into("<Q", changed, location + 8, new_hi)
                control_edits.append({"pc": hex(pc + (count - 1)*16), "instruction": span[2],
                                          "old_stall": vi_stall, "new_stall": vi_stall+q_stall,
                                          "reason": "Preserve VIADD R6 -> R2UR UR20 fixed latency",
                                          "old_high_word": hex(old_hi), "new_high_word": hex(new_hi)})
        for op in ops.values():
            for target in re.findall(r"(?:BRA|BSSY\s+B\d+,)\s+(0x[0-9a-f]+)", op):
                assert int(target, 16) not in moved
        def without_stall(word):
            lo, hi = struct.unpack("<QQ", word)
            return lo, hi & ~(15 << 41)
        assert collections.Counter(without_stall(raw[i:i+16]) for i in range(start, start+size, 16)) == \
               collections.Counter(without_stall(changed[i:i+16]) for i in range(start, start+size, 16))
        report.append({"chunks": chunks, "stages": stages, "function": function,
                           "instructions": mapping, "control_edits": control_edits})
    assert len(raw) == len(changed)
    differences = {i for i, (a, b) in enumerate(zip(raw, changed)) if a != b}
    assert differences and differences <= allowed
    args.out.mkdir(parents=True, exist_ok=False)
    dest = args.out / "libgemm_kstage.so"
    dest.write_bytes(changed)
    (args.out / "libgemm_kstage_original.so").write_bytes(raw)
    after_sass = []
    for item, old_sass in zip(report, original_sass):
        sass = subprocess.check_output(["cuobjdump", "--dump-sass", "--function", item["function"], str(dest)], text=True)
        before, after = parse(old_sass), parse(sass)
        reverse = {int(x["to_pc"], 16): int(x["from_pc"], 16) for x in item["instructions"]}
        assert before.keys() == after.keys()
        assert all(after[pc] == before[reverse.get(pc, pc)] for pc in before)
        assert [x for x in before.values() if x.startswith("QGMMA")] == \
               [x for x in after.values() if x.startswith("QGMMA")]
        after_sass.append(sass)
    for name in ("gemm_kstage.cu", "gemm_kstage.h", "tile_order.h", "build.json"):
        shutil.copy2(args.source.parent/name, args.out/name)
    (args.out / "original.sass").write_text("\n".join(original_sass))
    (args.out / "interleaved.sass").write_text("\n".join(after_sass))
    manifest = {"source_sha256": sha(raw), "result_sha256": sha(changed), "kernels": report,
                    "changed_bytes": len(differences), "all_other_bytes_identical": True,
                    "qgmma_order_preserved": True,
                    "control_changes": "One VIADD stall 1 -> 5; all other controls preserved",
                    "tail_kernels_unchanged": True,
                    "source_compile_path": str(args.source.parent.resolve()),
                    "lineinfo_note": "Original line tables retained; use instruction PC mapping"}
    (args.out / "patch.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("result_sha256", "changed_bytes")}))


if __name__ == "__main__":
    main()
