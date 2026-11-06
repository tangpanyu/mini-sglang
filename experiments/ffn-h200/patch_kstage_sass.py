"""Hash-bound Q4-before-scale-use patch for the K128/K256 GEMM experiment.

Only full-K specializations used for timing are patched. Odd-K tail kernels
remain compiler-generated. Whole instructions move with their controls, except
explicit stall extensions preserving descriptor arithmetic latency to R2UR.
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
    "74c2c32bca3a131cf92a97387b6d9e6663046a232e9563fa657215e91789ead1": {
        (1, 5, 0): [(0x12f0, 3), (0x2be0, 3)],
        (1, 6, 0): [(0x1310, 3), (0x2c00, 3)],
        (2, 3, 0): [(0x1250, 3), (0x19a0, 3), (0x31e0, 4), (0x3950, 3)],
        (2, 2, 0): [(0x1230, 3), (0x1980, 3), (0x31c0, 4), (0x3930, 3)],
        # The consumer-store variants already issue Q4 before scale FMUL.
        (2, 2, 1): [],
        (2, 2, 2): [],
        (2, 2, 3): [],
        (2, 2, 4): [(0x1250, 3), (0x19a0, 3), (0x3310, 5), (0x3a70, 3)],
    },
    # Cross-role output barriers use unaligned PTX barrier.sync/arrive.
    "dbac1c8d1a3bba632be52ba0211fb36f05f1686fb50d5c5a928dd8d6dca26f6d": {
        (1, 5, 0): [(0x12f0, 3), (0x2be0, 3)],
        (1, 6, 0): [(0x1310, 3), (0x2c00, 3)],
        (2, 3, 0): [(0x1250, 3), (0x19a0, 3), (0x31e0, 4), (0x3950, 3)],
        (2, 2, 0): [(0x1230, 3), (0x1980, 3), (0x31c0, 4), (0x3930, 3)],
        (2, 2, 1): [],
        (2, 2, 2): [],
        (2, 2, 3): [],
        (2, 2, 4): [(0x1250, 3), (0x19a0, 3), (0x3330, 5), (0x3a90, 3)],
    },
    # Half-output reuse: the first K128 of each GEMM is already interleaved;
    # move Q4 before both FMULs in the second K128. Old kernels are byte-identical.
    "7b7a4c59a7a0e1aadd923abc217fdd697ff14a73bbcbdf2803b560d6cd9fbba0": {
        (1, 5, 0): [(0x12f0, 3), (0x2be0, 3)],
        (1, 6, 0): [(0x1310, 3), (0x2c00, 3)],
        (2, 3, 0): [(0x1250, 3), (0x19a0, 3), (0x31e0, 4), (0x3950, 3)],
        (2, 2, 0): [(0x1230, 3), (0x1980, 3), (0x31c0, 4), (0x3930, 3)],
        (2, 2, 1): [],
        (2, 2, 2): [],
        (2, 2, 3): [],
        (2, 2, 4): [(0x1250, 3), (0x19a0, 3), (0x3330, 5), (0x3a90, 3)],
        (2, 2, 5): [(0x1980, 3), (0x3b80, 3)],
        (2, 3, 5): [(0x19a0, 3), (0x3ba0, 3)],
    },
}

# Fixed WG output ownership, with the input loader and output issuer in different
# warps. All twenty old full/tail kernels are byte-identical to half-output v1.
REVISIONS["8a4271121ab0964b434f7723e3191ea9d30be5ff986ed864bfd407a201d582d8"] = {
    **REVISIONS["7b7a4c59a7a0e1aadd923abc217fdd697ff14a73bbcbdf2803b560d6cd9fbba0"],
    (2, 3, 6): [(0x19b0, 3), (0x2150, 3), (0x3260, 3), (0x39b0, 3)],
    (2, 3, 7): [(0x1920, 4), (0x2010, 3), (0x3140, 4), (0x3880, 3)],
}
# V2 removes the named-barrier candidate after racecheck rejected that control.
# The remaining 22 full/tail kernel text sections are byte-identical to V1.
REVISIONS["be416cf6af9a07152b7f7e7620359a494af1b1ba7bbe32a82c82a9e881731588"] = {
    config: regions for config, regions in
    REVISIONS["8a4271121ab0964b434f7723e3191ea9d30be5ff986ed864bfd407a201d582d8"].items()
    if config != (2, 3, 7)
}
# Same mbarrier protocol with a warp-uniform WG index. The first U wave is
# already interleaved; one G window also prepares the next descriptor in UR12.
REVISIONS["d72f138b6cfa7fb3a904326869f8d41921ea61e438c0119320010957f8c58220"] = {
    **REVISIONS["be416cf6af9a07152b7f7e7620359a494af1b1ba7bbe32a82c82a9e881731588"],
    (2, 3, 8): [(0x1a80, 5), (0x2160, 3), (0x3960, 3)],
}
# Per-WG weight-scale caches. All previous 24 full/tail kernels are unchanged.
# First G/U waves already issue Q4 before scale use; reorder each second wave.
REVISIONS["a8e5537f16a543fd472574a231e3612e09a3898863ceb9cc0bb849610b03e552"] = {
    **REVISIONS["d72f138b6cfa7fb3a904326869f8d41921ea61e438c0119320010957f8c58220"],
    (2, 3, 9): [(0x2290, 3), (0x3ac0, 3)],
}
# WG-local output sync, then one filled arrival. All 26 prior kernels unchanged.
# G wave 0 needs the same descriptor-latency preservation as earlier controls.
REVISIONS["e3a5464550e7d8b95971f2345e87cd6977545f1fde2b396417d4ecce0ed34882"] = {
    **REVISIONS["a8e5537f16a543fd472574a231e3612e09a3898863ceb9cc0bb849610b03e552"],
    (2, 3, 10): [(0x1b50, 4), (0x22a0, 3), (0x3ae0, 3)],
}
# The output handoff uses unaligned barrier.sync for partial-CTA participation.
# Scale and descriptor instructions retain the same reviewed PCs and controls.
REVISIONS["2369e7bbc7ff5e6b07497f38fa809dc1eb522fb76f692a47adea0f2622931fe0"] = {
    **REVISIONS["e3a5464550e7d8b95971f2345e87cd6977545f1fde2b396417d4ecce0ed34882"],
}
# Direct A/B descriptor-base broadcasts. Mode 11 already places all four Q4s
# before scale FMULs; keep its machine code intact and patch the old controls.
REVISIONS["87d4a10e9d1c285fd5ac1e215d4a5506a77b7b011b40f0f73e309493c091fe2c"] = {
    **REVISIONS["2369e7bbc7ff5e6b07497f38fa809dc1eb522fb76f692a47adea0f2622931fe0"],
    (2, 3, 11): [],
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
    for config, regions in REVISIONS[sha(raw)].items():
        chunks, stages, *mode = config
        signature = f"gemm_kstageILi{chunks}ELi{stages}ELb0" + (f"ELi{mode[0]}" if mode else "")
        matches = [(b, n, s) for b, n, s in sections
                   if signature in n]
        assert len(matches) == 1
        base, name, sec = matches[0]
        start, size = base + sec[4], sec[5]
        function = name.removeprefix(".text.")
        sass = subprocess.check_output(["cuobjdump", "--dump-sass", "--function", function,
                                        str(args.source)], text=True)
        original_sass.append(sass)
        ops, mapping, control_edits = parse(sass), [], []
        if not regions:
            # Reviewed compiler schedule: every pair of scale FMUL follows Q4
            # and precedes its wait. Keep all instructions/controls untouched.
            pairs = [pc for pc, op in ops.items() if op.startswith("FMUL ") and
                     ops.get(pc + 16, "").startswith("FMUL ")]
            assert len(pairs) == 4
            for pc in pairs:
                q4 = max(p for p, op in ops.items() if p < pc and op.startswith("QGMMA") and "gsb0" in op)
                assert not any(op.startswith("WARPGROUP.DEPBAR") for p, op in ops.items() if q4 < p < pc)
        moved = {pc + i * 16 for pc, count in regions for i in range(count)}
        for pc, count in regions:
            span = [ops[pc + i * 16] for i in range(count)]
            assert all(x.startswith("FMUL ") for x in span[:2])
            assert span[-1].startswith("QGMMA.64x128x32") and "R24, gsb0" in span[-1]
            scale_regs = {int(r) for op in span[:2] for r in re.findall(r"\bR(\d+)\b", op)}
            assert scale_regs.isdisjoint(range(24, 88))
            if count == 4:
                # Reuses R6 after FMUL; preserve that ordering. Q4 reads the
                # uniform descriptors and R24..R87, so it can precede all three.
                assert span[2] in ("VIADD R6, R155, UR7", "VIADD R6, R155, UR9",
                                   "VIADD R2, R154, UR7", "VIADD R22, R159, UR6",
                                   "VIADD R2, R153, UR7")
            prepares_other_descriptor = count == 5 and span[3].startswith("R2UR ")
            if prepares_other_descriptor:
                # These two instructions build the next A descriptor in UR12.
                # Q4 reads UR20..23, so it may move before them. Their original
                # VIADD -> R2UR spacing remains unchanged after the rotation.
                assert span[2:4] == ["VIADD R2, R154, UR7", "R2UR UR12, R2"]
                assert "gdesc[UR20]" in span[-1]
            elif count == 5:
                assert span[2] in ("VIADD R4, R154, UR7", "VIADD R4, R154, UR9")
                assert span[3] == "LOP3.LUT R154, R4.reuse, 0x2, RZ, 0xfc, !PT"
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
            if count in (4, 5) and not prepares_other_descriptor:
                register = re.match(r"VIADD (R\d+),", span[2])[1]
                descriptor = re.search(r"gdesc\[(UR\d+)\]", span[-1])[1]
                assert ops[pc + count*16] == f"R2UR {descriptor}, {register}"
                # Originally VIADD(stall=1), Q4(stall=4), R2UR. Moving Q4 away
                # would reduce the VIADD -> R2UR spacing from 5 to 1 cycles.
                # Keep the original 5-cycle spacing explicitly on VIADD.
                location = start + pc + (count - 1)*16
                old_hi = struct.unpack_from("<Q", changed, location + 8)[0]
                vi_stall = (old_hi >> 41) & 15
                q_stall = cc & 15
                assert vi_stall + q_stall <= 15
                if count == 4:
                    assert vi_stall == 1 and q_stall == 4
                new_hi = (old_hi & ~(15 << 41)) | ((vi_stall + q_stall) << 41)
                struct.pack_into("<Q", changed, location + 8, new_hi)
                control_edits.append({"pc": hex(pc + (count - 1)*16), "instruction": span[-2],
                                          "old_stall": vi_stall, "new_stall": vi_stall+q_stall,
                                          "reason": f"Preserve descriptor arithmetic {register} -> R2UR {descriptor} latency",
                                          "old_high_word": hex(old_hi), "new_high_word": hex(new_hi)})
        for op in ops.values():
            for target in re.findall(r"(?:BRA|BSSY\s+B\d+,)\s+(0x[0-9a-f]+)", op):
                assert int(target, 16) not in moved
        def without_stall(word):
            lo, hi = struct.unpack("<QQ", word)
            return lo, hi & ~(15 << 41)
        assert collections.Counter(without_stall(raw[i:i+16]) for i in range(start, start+size, 16)) == \
               collections.Counter(without_stall(changed[i:i+16]) for i in range(start, start+size, 16))
        report.append({"chunks": chunks, "stages": stages, "output_mode": mode[0] if mode else 0, "function": function,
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
        pairs = [pc for pc, op in after.items() if op.startswith("FMUL ") and
                 after.get(pc + 16, "").startswith("FMUL ")]
        assert len(pairs) == 2 * item["chunks"]
        item["scale_windows"] = []
        for pc in pairs:
            q4 = max(p for p, op in after.items() if p < pc and op.startswith("QGMMA") and "gsb0" in op)
            wait = min(p for p, op in after.items() if p > q4 and op.startswith("WARPGROUP.DEPBAR"))
            assert q4 < pc < pc + 16 < wait
            item["scale_windows"].append({"q4_pc": hex(q4), "fmul_pcs": [hex(pc), hex(pc + 16)],
                                          "wait_pc": hex(wait)})
        after_sass.append(sass)
    for name in ("gemm_kstage.cu", "gemm_kstage.h", "tile_order.h", "build.json"):
        shutil.copy2(args.source.parent/name, args.out/name)
    (args.out / "original.sass").write_text("\n".join(original_sass))
    (args.out / "interleaved.sass").write_text("\n".join(after_sass))
    manifest = {"source_sha256": sha(raw), "result_sha256": sha(changed), "kernels": report,
                    "changed_bytes": len(differences), "all_other_bytes_identical": True,
                    "qgmma_order_preserved": True,
                    "control_changes": "Explicit descriptor dependency stall extensions listed per kernel; all other controls preserved",
                    "tail_kernels_unchanged": True,
                    "source_compile_path": str(args.source.parent.resolve()),
                    "lineinfo_note": "Original line tables retained; use instruction PC mapping"}
    (args.out / "patch.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("result_sha256", "changed_bytes")}))


if __name__ == "__main__":
    main()
