"""Patch the measured v10 ELF in place: LDS -> QGMMA4 -> FMUL -> FMUL.

This is intentionally tied to verified stage-3/stage-5 and four-stage M-wave builds. No assembler, recompilation,
register renaming, or control-code modification is used. The complete 16-byte
instructions (including dependency controls) move together. All other bytes,
including ELF metadata and branch targets, remain identical.
"""
import argparse
import collections
import hashlib
import json
import re
import shutil
import struct
import subprocess
from pathlib import Path


SOURCE_SHAS = {
    3: "edbba8f57c55ee0ea19eec82c34785775851d601e17d6f2f7b9e9a47da742120",
    5: "b6066c2546db52254283f7b7e8225a35c587584314d04a25b8f813c1e774ff0e",
}
EXPECTED = {
    0x10a0: (0x0000005d045d7220, 0x041fe20000400000),
    0x10b0: (0x0000008704877220, 0x002fe20000400000),
    0x10c0: (0x01e00000141879f3, 0x000fe60008000818),
    0x2b70: (0x0000008510857220, 0x041fe20000400000),
    0x2b80: (0x0000008710877220, 0x002fe20000400000),
    0x2b90: (0x01e00000141879f3, 0x000fe60008000818),
}
EARLY_QUERY_SHA = "53c4ca85fba0db09eaf4bc6720347f2f0407e8046d706938971d3cb799786ec0"
EARLY_QUERY_EXPECTED = {
    0x11a0: (0x0000000213027220, 0x041fe20000400000),
    0x11b0: (0x0000008813137220, 0x002fe20000400000),
    0x11c0: (0x01e00000141879f3, 0x000fe60008000818),
    0x2d40: (0x0000000d840d7220, 0x041fe20000400000),
    0x2d50: (0x0000008784847220, 0x004fe20000400000),
    0x2d60: (0x01e00000141879f3, 0x000fe60008000818),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def elf_sections(data, base):
    h = struct.unpack_from("<16sHHIQQQIHHHHHH", data, base)
    assert h[0][:6] == b"\x7fELF\x02\x01" and h[2] == 190
    sections = [struct.unpack_from("<IIQQQQIIQQ", data, base + h[6] + i*h[11])
                for i in range(h[12])]
    strings_section = sections[h[13]]
    strings = data[base+strings_section[4]:base+strings_section[4]+strings_section[5]]
    return [(strings[s[0]:].split(b"\0")[0].decode(), s) for s in sections]


def patch_wave_build(source, out, block_m):
    """Hash-bound M128/M256 four-stage builds; preserve the order of all MMAs.

    M128 moves Q4 over two FMULs. M256's first wave is already Q1..Q4 before
    scale loads; its second wave moves the intact Q2/Q3/Q4 sequence over the
    two FMULs. Moving only Q4 there would incorrectly reorder K accumulation.
    """
    known = {
        "25d23f581abd9e6580bdfef3a46aac18f7529aaeba11fe9c5037ab66677c1389": (128, (0x1190, 0x2d30), (2, 0, 1)),
        "a384de37293961c4d30c83280106a4b1cb6fde28ef08982cb0496f373075910a": (256, (0x1870, 0x4870), (2, 3, 4, 0, 1)),
        # Corrected revision: skip the entire debug-store loop when null.
        "5e87c7e0d0665293bacdd17810e6a6d0bc912f75faa81faf1cca9c043bce7009": (128, (0x1180, 0x2d20), (2, 0, 1)),
        "547670191d18b105bc6a275956a8c8f0b2b1a325ce277325472b6a2ef96a4daa": (256, (0x1870, 0x4830), (2, 3, 4, 0, 1)),
    }
    raw = source.read_bytes()
    digest = sha(raw)
    assert digest in known, "Unreviewed wave build"
    expected_m, starts, permutation = known[digest]
    assert expected_m == block_m
    matches = []
    for m in re.finditer(b"\x7fELF", raw):
        if m.start():
            for name, section in elf_sections(raw, m.start()):
                if name.startswith(".text.") and f"fused_ffn_v10_wavesILi{block_m}ELi4E" in name:
                    matches.append((m.start(), name, section))
    assert len(matches) == 1
    base, section_name, section = matches[0]
    code_start, code_size = base + section[4], section[5]
    function = section_name.removeprefix(".text.")
    original = subprocess.check_output(["cuobjdump", "--dump-sass", "--function", function, str(source)], text=True)
    parse = lambda text: {int(pc, 16): op.strip() for pc, op in
                          re.findall(r"/\*([0-9a-f]+)\*/\s+(.*?)\s*;", text)}
    before = parse(original)
    patched, mapping = bytearray(raw), []
    changed_pcs = {s + i * 16 for s in starts for i in range(len(permutation))}
    for start in starts:
        ops = [before[start + i * 16] for i in range(len(permutation))]
        assert all(op.startswith("FMUL ") for op in ops[:2])
        assert all(op.startswith("QGMMA.") for op in ops[2:])
        assert "gsb0" in ops[-1]
        scale_regs = {int(r) for op in ops[:2] for r in re.findall(r"\bR(\d+)\b", op)}
        assert scale_regs.isdisjoint(range(24, 88))
        for i in range(2, len(permutation)):
            high = struct.unpack_from("<QQ", raw, code_start + start + i * 16)[1]
            cc = (high >> 41) & 0x1ffff
            assert (cc >> 11) == 0 and ((cc >> 5) & 7) == 7 and ((cc >> 8) & 7) == 7
        for new_i, old_i in enumerate(permutation):
            new_pc, old_pc = start + new_i * 16, start + old_i * 16
            encoded = raw[code_start + old_pc:code_start + old_pc + 16]
            patched[code_start + new_pc:code_start + new_pc + 16] = encoded
            mapping.append({"from_pc": hex(old_pc), "to_pc": hex(new_pc),
                            "encoding": encoded.hex(), "sass": before[old_pc]})
    for op in before.values():
        for target in re.findall(r"(?:BRA|BSSY\s+B\d+,)\s+(0x[0-9a-f]+)", op):
            assert int(target, 16) not in changed_pcs
    changed = [i for i, (a, b) in enumerate(zip(raw, patched)) if a != b]
    assert set(changed) <= {code_start + pc + i for pc in changed_pcs for i in range(16)}
    assert len(raw) == len(patched)
    old_code, new_code = raw[code_start:code_start+code_size], patched[code_start:code_start+code_size]
    assert collections.Counter(old_code[i:i+16] for i in range(0, code_size, 16)) == \
           collections.Counter(bytes(new_code[i:i+16]) for i in range(0, code_size, 16))
    out.mkdir(parents=True, exist_ok=False)
    (out / "libffn_original.so").write_bytes(raw)
    destination = out / "libffn_interleaved.so"
    destination.write_bytes(patched)
    interleaved = subprocess.check_output(["cuobjdump", "--dump-sass", "--function", function, str(destination)], text=True)
    after = parse(interleaved)
    assert before.keys() == after.keys()
    reverse = {int(x["to_pc"], 16): int(x["from_pc"], 16) for x in mapping}
    assert all(after[pc] == before[reverse.get(pc, pc)] for pc in before)
    assert [op for op in before.values() if op.startswith("QGMMA")] == \
           [op for op in after.values() if op.startswith("QGMMA")]
    for name in ("ffn_ablation.cu", "ffn_v10_waves.cuh", "ffn.h", "tile_order.h", "build.json"):
        shutil.copy2(source.parent / name, out / ("original-build.json" if name == "build.json" else name))
    (out / "original.sass").write_text(original)
    (out / "interleaved.sass").write_text(interleaved)
    (out / "interleaved.resources.txt").write_text(subprocess.check_output(
        ["cuobjdump", "--dump-resource-usage", str(destination)], text=True))
    manifest = {"source": str(source.resolve()), "source_sha256": digest,
                "result_sha256": sha(patched), "block_m": block_m, "stages": 4,
                "function": function, "code_file_offset": code_start, "code_size": code_size,
                "instructions": mapping, "changed_bytes": len(changed),
                "all_other_bytes_identical": True, "all_qgmma_order_identical": True,
                "instruction_multiset_and_control_bits_identical": True,
                "lineinfo_note": "Original line tables retained; use PC mapping for moved instructions."}
    (out / "patch.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("source_sha256", "result_sha256", "block_m", "changed_bytes")}))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stages", type=int, choices=(3, 4, 5), default=3)
    p.add_argument("--wave-m", type=int, choices=(128, 256), help="Reviewed four-stage M-wave build")
    p.add_argument("--early-query", action="store_true",
                   help="Patch the hash-bound stage-5 early-barrier-query build")
    args = p.parse_args()
    if args.wave_m:
        assert args.stages == 4 and not args.early_query
        return patch_wave_build(args.source, args.out, args.wave_m)
    assert args.stages in (3, 5)
    raw = args.source.read_bytes()
    assert not args.early_query or args.stages == 5
    assert sha(raw) == (EARLY_QUERY_SHA if args.early_query else SOURCE_SHAS[args.stages]), \
        "Refuse to patch a different build"
    prefix = f".text._Z9fused_ffnILi10ELi{args.stages}ELb1"
    # The verified stage-5 build has the same six instruction encodings at +0x40.
    offset = 0x40 if args.stages == 5 else 0
    expected = (EARLY_QUERY_EXPECTED if args.early_query else
                {pc + offset: words for pc, words in EXPECTED.items()})
    starts = (0x11a0, 0x2d40) if args.early_query else (0x10a0 + offset, 0x2b70 + offset)
    args.out.mkdir(parents=True, exist_ok=True)
    destination = args.out / "libffn_interleaved.so"
    assert not destination.exists(), "Use a new output directory"
    matches = []
    for m in re.finditer(b"\x7fELF", raw):
        if not m.start():
            continue
        for name, s in elf_sections(raw, m.start()):
            if name.startswith(prefix):
                matches.append((m.start(), name, s))
    assert len(matches) == 1
    base, section_name, section = matches[0]
    code_start, code_size = base + section[4], section[5]
    for pc, words in expected.items():
        assert struct.unpack_from("<QQ", raw, code_start+pc) == words, hex(pc)

    patched = bytearray(raw)
    mapping = []
    for start in starts:
        # FMULs retain their LDS wait masks and remain adjacent (same reuse hint).
        # QGMMA's descriptors are already prepared; its outputs R24..R87 are
        # disjoint from scale operands, including R2/R19/R136 and
        # R13/R132/R135 in the early-query build.
        for new_pc, old_pc in zip(range(start, start+48, 16),
                                  (start+32, start, start+16)):
            patched[code_start+new_pc:code_start+new_pc+16] = raw[code_start+old_pc:code_start+old_pc+16]
            mapping.append({"from_pc": hex(old_pc), "to_pc": hex(new_pc),
                            "encoding": raw[code_start+old_pc:code_start+old_pc+16].hex()})
    changed = [i for i, (a, b) in enumerate(zip(raw, patched)) if a != b]
    allowed = {code_start+pc+i for pc in expected for i in range(16)}
    assert changed and set(changed) <= allowed and len(raw) == len(patched)
    old_code, new_code = raw[code_start:code_start+code_size], patched[code_start:code_start+code_size]
    assert collections.Counter(old_code[i:i+16] for i in range(0, code_size, 16)) == \
           collections.Counter(bytes(new_code[i:i+16]) for i in range(0, code_size, 16))
    (args.out / "libffn_original.so").write_bytes(raw)
    destination.write_bytes(patched)
    for name in ("ffn_ablation.cu", "ffn.h", "tile_order.h", "build.json"):
        shutil.copy2(args.source.parent/name, args.out/("original-build.json" if name == "build.json" else name))
    function = section_name.removeprefix(".text.")
    sass = {}
    for label in ("original", "interleaved"):
        library = args.out/f"libffn_{label}.so"
        sass[label] = subprocess.check_output(
            ["cuobjdump", "--dump-sass", "--function", function, str(library)], text=True)
        (args.out/f"{label}.sass").write_text(sass[label])
        resources = subprocess.check_output(["cuobjdump", "--dump-resource-usage", str(library)], text=True)
        (args.out/f"{label}.resources.txt").write_text(resources)
    def parse(text):
        return {int(pc, 16): op.strip() for pc, op in
                re.findall(r"/\*([0-9a-f]+)\*/\s+(.*?)\s*;", text)}
    before, after = parse(sass["original"]), parse(sass["interleaved"])
    assert before.keys() == after.keys()
    for pc in before:
        origin = next((int(r["from_pc"], 16) for r in mapping if int(r["to_pc"], 16) == pc), pc)
        assert after[pc] == before[origin], hex(pc)
        for target in re.findall(r"(?:BRA|BSSY\s+B\d+,)\s+(0x[0-9a-f]+)", before[pc]):
            assert int(target, 16) not in expected, "Incoming branch into changed region"
    for row in mapping:
        row["sass"] = before[int(row["from_pc"], 16)]
    manifest = {"source": str(args.source.resolve()), "source_sha256": sha(raw), "stages": args.stages,
                "early_barrier_query": args.early_query,
                "result_sha256": sha(patched), "function": function,
                "embedded_elf_offset": base, "code_file_offset": code_start,
                "code_size": code_size, "changed_bytes": len(changed), "instructions": mapping,
                "instruction_multiset_and_control_bits_identical": True,
                "all_bytes_outside_six_instruction_slots_identical": True,
                "lineinfo_note": "Original line tables retained; use this PC mapping for moved instructions.",
                "schedule": "Q1,Q2,Q3,LDS scales,Q4,FMUL0,FMUL1,wait0,FFMA",
                "scope": "Only v10 gate/up scale-use order; not a complete DeepGEMM schedule transplant."}
    (args.out/"patch.json").write_text(json.dumps(manifest, indent=2)+"\n")
    print(json.dumps({k: manifest[k] for k in ("source_sha256", "result_sha256", "changed_bytes", "schedule")}, indent=2))


if __name__ == "__main__":
    main()
