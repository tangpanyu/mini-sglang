"""Patch the measured v10 ELF in place: LDS -> QGMMA4 -> FMUL -> FMUL.

This is intentionally tied to verified stage-3/stage-5 builds. No assembler, recompilation,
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--stages", type=int, choices=(3, 5), default=3)
    p.add_argument("--early-query", action="store_true",
                   help="Patch the hash-bound stage-5 early-barrier-query build")
    args = p.parse_args()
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
