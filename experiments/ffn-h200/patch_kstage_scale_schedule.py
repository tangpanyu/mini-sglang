"""Isolate scale scheduling in one reviewed SM90 binary, without recompiling.

Two candidates move FMUL after Q4; the second also moves A-scale LDS after
Q1/Q2. Optional --four-desc prepares four independent descriptor groups in
consumer-dead URs. B-scale preloads, all R allocations, the maximum UR index
and every other kernel stay unchanged. Control-field interpretation follows
the existing local patcher, not a public NVIDIA SASS specification; H200
validation is required. Each output package retains the exact PC mapping.
"""
import argparse
import collections
import copy
import json
import re
import shutil
import struct
import subprocess
from pathlib import Path

from patch_v10_scale_sass import elf_sections, sha
from patch_kstage_sass import parse

SOURCE_SHA = "c5ba21524bacfc678d532c03992d2fcfe72dca83cb64ef3288840ccf1a16b956"
LABEL_PREFIX = "k256_s3_wg_mbarrier_"
# A LDS0, A LDS1, Q1, FMUL0, FMUL1, Q4, wait: G0/G1/U0/U1.
WAVES = (
    (0x1a50, 0x1a80, 0x1ab0, 0x1b00, 0x1b10, 0x1bc0, 0x1c10),
    (0x2020, 0x2030, 0x2050, 0x20a0, 0x20b0, 0x2160, 0x2210),
    (0x30c0, 0x30f0, 0x3120, 0x3170, 0x3180, 0x3230, 0x3280),
    (0x3690, 0x36a0, 0x36c0, 0x3710, 0x3720, 0x37d0, 0x3880),
)


def access(op):
    """Physical value dependencies for the reviewed, branch-free windows."""
    assert not op.startswith("@"), op
    registers = set(re.findall(r"\b(?:UR|R|UP|P)\d+\b", op))
    if op.startswith("QGMMA"):
        accum = {f"R{i}" for i in range(24, 88)}
        base = int(re.search(r"gdesc\[UR(\d+)\]", op)[1])
        reads = {f"UR{i}" for i in range(base, base + 4)}
        if "RZ, !UPT" not in op:
            reads |= accum
        return reads, accum
    if op == "WARPGROUP.ARRIVE":
        return set(), set()
    assert op.split()[0] in {
        "LDS", "FMUL", "UIADD3", "UMOV", "UISETP.GE.AND", "PLOP3.LUT"
    }, op
    dest = re.match(r"\S+ ((?:UR|R|UP|P)\d+),", op)[1]
    # Include the destination as an input when it occurs again (FMUL in place).
    reads = set(re.findall(r"\b(?:UR|R|UP|P)\d+\b", op.split(",", 1)[1]))
    assert registers == reads | {dest}
    return reads, {dest}


def patch(raw, start, ops, interleave):
    result = bytearray(raw)
    mappings, controls, windows, touched = [], [], [], set()
    for a0, a1, q1, f0, f1, q4, wait in WAVES:
        assert ops[a0].startswith("LDS ") and ops[a1].startswith("LDS ")
        assert ops[f0].startswith("FMUL ") and ops[f1].startswith("FMUL ")
        assert "gsb0" in ops[q4] and ops[wait].startswith("WARPGROUP.DEPBAR")
        first = a0 if interleave else f0
        old = list(range(first, q4 + 16, 16))
        qg = [pc for pc in range(q1, q4 + 16, 16) if ops[pc].startswith("QGMMA")]
        assert len(qg) == 4
        removed = {f0, f1} | ({a0, a1} if interleave else set())
        order = []
        for pc in old:
            if pc not in removed:
                order.append(pc)
            if interleave and pc == qg[0]:
                order.append(a0)
            if interleave and pc == qg[1]:
                order.append(a1)
        order += [f0, f1]
        assert sorted(order) == old
        pos = {pc: i for i, pc in enumerate(order)}
        # Every inverted pair must be independent, including the descriptor
        # registers and the full 64-register asynchronous accumulator range.
        for i, left in enumerate(old):
            lr, lw = access(ops[left])
            for right in old[i + 1:]:
                if pos[left] > pos[right]:
                    rr, rw = access(ops[right])
                    assert not (lw & (rr | rw) or lr & rw), (hex(left), hex(right))
        for pc in (a0, a1, f0, f1):
            assert access(ops[pc])[1].isdisjoint({f"R{i}" for i in range(24, 88)})
        for new, origin in zip(old, order):
            result[start + new:start + new + 16] = raw[start + origin:start + origin + 16]
            touched.add(new)
            mappings.append({"from_pc": hex(origin), "to_pc": hex(new), "sass": ops[origin]})

        def extend(origin, extra, reason):
            pc = old[pos[origin]] if origin in pos else origin
            lo, hi = struct.unpack_from("<QQ", result, start + pc)
            stall = (hi >> 41) & 15
            assert stall + extra <= 15
            new_hi = (hi & ~(15 << 41)) | ((stall + extra) << 41)
            struct.pack_into("<QQ", result, start + pc, lo, new_hi)
            touched.add(pc)
            controls.append({"pc": hex(pc), "source_pc": hex(origin), "sass": ops[origin],
                             "old_stall": stall, "new_stall": stall + extra, "reason": reason})

        # UMOV UR11 -> Q2 originally includes FMUL stalls 1+5. Retain its
        # original seven-cycle issue spacing when those instructions move.
        assert ops[f0 - 16] == "UMOV UR11, 0x40000040"
        assert [((struct.unpack_from("<Q", raw, start + p + 8)[0] >> 41) & 15)
                for p in (f0 - 16, f0, f1)] == [1, 1, 5]
        extend(f0 - 16, 6, "Preserve original UMOV UR11 to Q2 issue distance")
        if interleave and a1 != a0 + 16:
            # Moving LDS1 removes one cycle between predicate production and
            # its PLOP3 use before Q1. Preserve that original separation too.
            assert ops[a1 - 16].startswith("UISETP.GE.AND UP1")
            extend(a1 - 16, 1, "Preserve original UP1 to PLOP3 issue distance")
        translated = {origin: new for new, origin in zip(old, order)}
        qnew = [translated.get(pc, pc) for pc in qg]
        anew = [translated.get(pc, pc) for pc in (a0, a1)]
        fnew = [translated[pc] for pc in (f0, f1)]
        assert qnew[-1] < fnew[0] < fnew[1] < wait
        if interleave:
            assert qnew[0] < anew[0] < qnew[1] < anew[1] < qnew[2]
        windows.append({"qgmma_pcs": list(map(hex, qnew)), "q4_pc": hex(qnew[-1]),
                        "fmul_pcs": list(map(hex, fnew)), "wait_pc": hex(wait),
                        "a_scale_lds_pcs": list(map(hex, anew)),
                        "fmul_after_q4": True, "a_lds_interleaved": interleave})
    for op in ops.values():
        for target in re.findall(r"(?:BRA|BSSY\s+B\d+,)\s+(0x[0-9a-f]+)", op):
            assert int(target, 16) not in touched, "Branch into edited instruction slots"
    allowed = {start + p + i for p in touched for i in range(16)}
    diffs = {i for i, (a, b) in enumerate(zip(raw, result)) if a != b}
    assert diffs and diffs <= allowed and len(raw) == len(result)
    return bytes(result), mappings, controls, windows, len(diffs)


def patch_four_descriptors(raw, start, ops):
    """Use consumer-dead UR32..43, already within this kernel's UR range.

    Keep Q1 in UR8..11, prepare Q2/Q3/Q4 in separate groups before Q1,
    interleave A LDS after Q1/Q2, then multiply after Q4. Register renaming
    applies only to those descriptor definitions and their QGMMA uses.
    """
    pending, visited = [0x480], set()
    while pending:
        pc = pending.pop()
        if pc in visited:
            continue
        visited.add(pc)
        op = ops[pc]
        assert not re.search(r"\bUR(?:3[2-9]|4[0-3])\b", op), (hex(pc), op)
        branch = re.search(r"\bBRA (0x[0-9a-f]+)", op)
        if branch:
            pending.append(int(branch[1], 16))
        if op == "EXIT" or op.startswith("BRA "):
            continue
        pending.append(pc + 16)
    assert 0x41a0 in visited and 0x41b0 not in visited
    assert max(int(r) for op in ops.values() for r in re.findall(r"\bUR(\d+)\b", op)) == 43
    result = bytearray(raw)
    mapping, controls, windows, renamed, touched = [], [], [], [], set()
    for a0, a1, q1, f0, f1, q4, wait in WAVES:
        old = list(range(a0, q4 + 16, 16))
        qg = [pc for pc in old if ops[pc].startswith("QGMMA")]
        prep = [[pc for pc in range(qg[j - 1] + 16, qg[j], 16)
                 if ops[pc].startswith(("UIADD3 UR8,", "UIADD3 UR10,", "UMOV UR9,", "UMOV UR11,"))]
                for j in range(1, 4)]
        assert all(len(group) == 4 for group in prep)
        encoded = {pc: bytearray(raw[start + pc:start + pc + 16]) for pc in old}
        expected = {pc: ops[pc] for pc in old}
        for group, q, base in zip(prep, qg[1:], (32, 36, 40)):
            for pc in group:
                dest = int(re.match(r"\S+ UR(\d+),", ops[pc])[1])
                target = base + dest - 8
                lo, hi = struct.unpack("<QQ", encoded[pc])
                assert (lo >> 16) & 63 == dest
                lo = (lo & ~(63 << 16)) | (target << 16)
                encoded[pc][:] = struct.pack("<QQ", lo, hi)
                expected[pc] = re.sub(r"^(\S+ )UR\d+", rf"\g<1>UR{target}", ops[pc])
                renamed.append({"source_pc": hex(pc), "from": f"UR{dest}", "to": f"UR{target}"})
            lo, hi = struct.unpack("<QQ", encoded[q])
            assert (lo >> 24) & 63 == 8
            encoded[q][:] = struct.pack("<QQ", (lo & ~(63 << 24)) | (base << 24), hi)
            expected[q] = ops[q].replace("gdesc[UR8]", f"gdesc[UR{base}]")
            renamed.append({"source_pc": hex(q), "from": "gdesc[UR8]", "to": f"gdesc[UR{base}]"})
        prefix = [pc for pc in old if pc < q1 and pc not in (a0, a1)]
        order = prefix + [pc for group in prep for pc in group] + [q1, a0, qg[1], a1, qg[2], qg[3], f0, f1]
        assert sorted(order) == old
        pos = {pc: i for i, pc in enumerate(order)}
        for i, left in enumerate(old):
            lr, lw = access(expected[left])
            for right in old[i + 1:]:
                if pos[left] > pos[right]:
                    rr, rw = access(expected[right])
                    assert not (lw & (rr | rw) or lr & rw), (hex(left), hex(right))
        def stall(pc, original=False):
            word = raw[start + pc:start + pc + 16] if original else encoded[pc]
            return (struct.unpack("<QQ", word)[1] >> 41) & 15
        def set_stall(pc, value, reason):
            lo, hi = struct.unpack("<QQ", encoded[pc])
            before = (hi >> 41) & 15
            assert 0 <= value <= 15
            encoded[pc][:] = struct.pack("<QQ", lo, (hi & ~(15 << 41)) | (value << 41))
            controls.append({"pc": hex(old[pos[pc]]), "source_pc": hex(pc),
                             "sass": expected[pc], "old_stall": before, "new_stall": value, "reason": reason})
        # Independent preparation replaces the waits previously inserted
        # immediately before each QGMMA. Preserve every descriptor operand's
        # original fixed-latency distance, checked explicitly below.
        for group in prep:
            pc = group[-1]
            if stall(pc) != 1:
                set_stall(pc, 1, "Other independent descriptor preparation now separates definition from use")
        for group, q in zip(prep, qg[1:]):
            deficit = max(sum(stall(pc, True) for pc in range(origin, q, 16)) -
                          sum(stall(pc) for pc in order[pos[origin]:pos[q]]) for origin in group)
            if deficit > 0:
                previous = order[pos[q] - 1]
                set_stall(previous, stall(previous) + deficit, "Preserve all original descriptor definition-to-QGMMA issue distances")
            for origin in group:
                assert sum(stall(pc) for pc in order[pos[origin]:pos[q]]) >= sum(stall(pc, True) for pc in range(origin, q, 16))
        # Check actual 64-bit A/B descriptor values at every QGMMA, using
        # independent entry register values for this straight-line window.
        def descriptors(sequence, texts):
            regs = {f"UR{i}": 0x10000 + i * 1024 for i in range(64)}
            regs.update(UR9=0x40000040, UR11=0x40000040)
            values = []
            for pc in sequence:
                op = texts[pc]
                if op.startswith("UMOV "):
                    dest, src = re.match(r"UMOV (UR\d+), (\w+)", op).groups()
                    regs[dest] = regs[src] if src.startswith("UR") else int(src, 0)
                elif op.startswith("UIADD3 "):
                    dest, src, imm = re.match(r"UIADD3 (UR\d+), (UR\d+), (0x[0-9a-f]+), URZ", op).groups()
                    regs[dest] = (regs[src] + int(imm, 16)) & 0xffffffff
                elif op.startswith("QGMMA"):
                    base = int(re.search(r"gdesc\[UR(\d+)\]", op)[1])
                    values.append(tuple(regs[f"UR{i}"] for i in range(base, base + 4)))
            return values
        assert descriptors(old, ops) == descriptors(order, expected)
        for pc, origin in zip(old, order):
            result[start + pc:start + pc + 16] = encoded[origin]
            touched.add(pc)
            mapping.append({"from_pc": hex(origin), "to_pc": hex(pc), "sass": expected[origin]})
        translate = lambda pc: old[pos[pc]]
        windows.append({"qgmma_pcs": [hex(translate(q)) for q in qg], "q4_pc": hex(translate(q4)),
                        "descriptor_registers": ["UR8", "UR32", "UR36", "UR40"],
                        "fmul_pcs": [hex(translate(f0)), hex(translate(f1))], "wait_pc": hex(wait),
                        "a_scale_lds_pcs": [hex(translate(a0)), hex(translate(a1))],
                        "fmul_after_q4": True, "a_lds_interleaved": True})
    for op in ops.values():
        for target in re.findall(r"(?:BRA|BSSY\s+B\d+,)\s+(0x[0-9a-f]+)", op):
            assert int(target, 16) not in touched
    diffs = {i for i, (a, b) in enumerate(zip(raw, result)) if a != b}
    assert diffs <= {start + p + i for p in touched for i in range(16)}
    return bytes(result), mapping, controls, windows, len(diffs), renamed, len(visited)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source-package", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--four-desc", action="store_true", help="Also prepare four separately allocated descriptor groups")
    args = p.parse_args()
    source = args.source_package / "libgemm_kstage_original.so"
    raw = source.read_bytes()
    assert sha(raw) == SOURCE_SHA, "Refuse unreviewed compiler binary"
    old_manifest = json.loads((args.source_package / "patch.json").read_text())
    records = {r["output_mode"]: r for r in old_manifest["kernels"]}
    function = records[14]["function"]
    matches = []
    for m in re.finditer(b"\x7fELF", raw):
        if m.start():
            matches.extend((m.start() + s[4], s[5]) for n, s in elf_sections(raw, m.start())
                           if n == ".text." + function)
    assert len(matches) == 1
    start, size = matches[0]
    original = subprocess.check_output(["cuobjdump", "--dump-sass", "--function", function, str(source)], text=True)
    ops = parse(original)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "libgemm_kstage_original.so").write_bytes(raw)
    (args.out / "compiler.sass").write_text(original)
    manifest = {"source_sha256": SOURCE_SHA, "source_compile_path": old_manifest["source_compile_path"],
                "kernels": [], "libraries": {"libgemm_kstage_original.so": SOURCE_SHA},
                "tail_kernels_unchanged": True, "all_other_kernels_identical": True,
                "qgmma_order_preserved": True, "register_allocation_unchanged": True,
                "b_scale_preloads_unchanged": True,
                "lineinfo_note": "Original line tables retained; use the instruction PC mappings."}
    for mode, label in ((12, "direct_desc"), (14, "direct_early")):
        r = copy.deepcopy(records[mode])
        r["label"] = LABEL_PREFIX + label
        manifest["kernels"].append(r)
    for interleave, name, label in (
        (False, "libgemm_kstage_late_fmul.so", "late_fmul"),
        (True, "libgemm_kstage.so", "interleaved_lds"),
    ):
        patched, mapping, controls, windows, differences = patch(raw, start, ops, interleave)
        (args.out / name).write_bytes(patched)
        text = subprocess.check_output(["cuobjdump", "--dump-sass", "--function", function, str(args.out / name)], text=True)
        after = parse(text)
        reverse = {int(x["to_pc"], 16): int(x["from_pc"], 16) for x in mapping}
        assert ops.keys() == after.keys()
        assert all(after[pc] == ops[reverse.get(pc, pc)] for pc in ops)
        assert [v for v in ops.values() if v.startswith("QGMMA")] == [v for v in after.values() if v.startswith("QGMMA")]
        def normalized_words(data):
            return collections.Counter((lo, hi & ~(15 << 41)) for lo, hi in
                                       struct.iter_unpack("<QQ", data[start:start + size]))
        assert normalized_words(raw) == normalized_words(patched)
        (args.out / (label + ".sass")).write_text(text)
        r = copy.deepcopy(records[14])
        r.update(label=LABEL_PREFIX + label, instructions=mapping, control_edits=controls,
                 scale_windows=windows, changed_bytes=differences)
        r["verified_sass"] = [{"pc": inst["pc"], "sass": after[int(inst["pc"], 16)]}
                              for inst in r["verified_sass"]]
        manifest["kernels"].append(r)
        manifest["libraries"][name] = sha(patched)
    if args.four_desc:
        patched, mapping, controls, windows, differences, renamed, reachable = patch_four_descriptors(raw, start, ops)
        name = "libgemm_kstage_four_desc.so"
        (args.out / name).write_bytes(patched)
        text = subprocess.check_output(["cuobjdump", "--dump-sass", "--function", function, str(args.out / name)], text=True)
        after = parse(text)
        expected = {int(x["to_pc"], 16): x["sass"] for x in mapping}
        assert ops.keys() == after.keys()
        assert all(after[pc] == expected.get(pc, ops[pc]) for pc in ops)
        assert collections.Counter(x.split()[0] for x in ops.values()) == collections.Counter(x.split()[0] for x in after.values())
        (args.out / "four_desc_interleaved.sass").write_text(text)
        r = copy.deepcopy(records[14])
        r.update(label=LABEL_PREFIX + "four_desc_interleaved", instructions=mapping, control_edits=controls,
                 scale_windows=windows, changed_bytes=differences, register_renames=renamed,
                 consumer_cfg_instructions_checked=reachable, uniform_register_max_unchanged=43)
        r["verified_sass"] = [{"pc": inst["pc"], "sass": after[int(inst["pc"], 16)]}
                              for inst in r["verified_sass"]]
        manifest["kernels"].append(r)
        manifest["libraries"][name] = sha(patched)
        manifest["register_allocation_unchanged"] = False
        manifest["register_note"] = "Four-descriptor candidate renames descriptor-only URs to consumer-dead UR32..43; maximum UR and all R allocations stay unchanged."
    manifest["result_sha256"] = manifest["libraries"]["libgemm_kstage.so"]
    for name in ("gemm_kstage.cu", "gemm_kstage.h", "tile_order.h", "build.json", "command.json"):
        shutil.copy2(args.source_package / name, args.out / name)
    (args.out / "patch.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"libraries": manifest["libraries"],
                      "changed_bytes": {r["label"]: r.get("changed_bytes", 0) for r in manifest["kernels"]}}, indent=2))


if __name__ == "__main__":
    main()
