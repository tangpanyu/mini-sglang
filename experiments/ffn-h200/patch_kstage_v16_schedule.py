"""Pinned variant16 SASS ablations: Q4 after scale LDS and next-wave descriptors.

Unlike the mode14 experiment, Q1 stays at its original issue position. The
descriptor candidate prepares the next K128's descriptor after the current
QGMMA has consumed that group, following DeepGEMM's reuse pattern. Both A and
B advance here (K waves); DeepGEMM's M wave only advances A.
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

from patch_kstage_sass import parse
from patch_kstage_scale_schedule import SOURCE_SHA
from patch_v10_scale_sass import elf_sections, sha

PREFIX = "k256_s3_wg_mbarrier_"
REG = r"\b(?:UR|R|UP|P)\d+\b"


def operands(text):
    predicate = re.match(r"@!?((?:UP|P)\d+)\s+", text)
    op = text[predicate.end():] if predicate else text
    if op.startswith("QGMMA"):
        base = int(re.search(r"gdesc\[UR(\d+)\]", op)[1])
        acc = [f"R{i}" for i in range(24, 88)]
        reads = [f"UR{i}" for i in range(base, base + 4)]
        return reads + ([] if "RZ, !UPT" in op else acc), acc
    if op.startswith("WARPGROUP"):
        return [f"R{i}" for i in range(24, 88)], []
    assert op.split()[0] in {
        "UIADD3", "UMOV", "ULEA", "LEA", "LDS", "FMUL", "FFMA", "LOP3.LUT",
        "ULOP3.LUT", "UISETP.GE.AND", "UISETP.NE.AND", "USEL", "PLOP3.LUT", "UPRMT",
    }, op
    dest = re.match(r"\S+ ((?:UR|R|UP|P)\d+),", op)[1]
    reads = re.findall(REG, op.split(",", 1)[1])
    if predicate:
        reads += [predicate[1], dest]
    return reads, [dest]


def trace(sequence, texts):
    """Track reaching definitions, including the four descriptor words.

    Immediate UMOVs are equivalent values, not distinct definitions. Every
    other operation's read signatures must match before its outputs are
    labelled by original PC. This permits register renames, not changed math.
    """
    values, signatures = {}, {}
    for pc in sequence:
        op = texts[pc]
        reads, writes = operands(op)
        signatures[pc] = [values.get(r, ("entry", r)) for r in reads]
        if op.startswith("UMOV "):
            src = op.split(", ")[1]
            result = values.get(src, ("entry", src)) if src.startswith("UR") else ("constant", int(src, 0))
            values[writes[0]] = result
        else:
            for i, dest in enumerate(writes):
                values[dest] = ("definition", pc, i)
    return signatures, values


def consumer_register_check(ops, exit_pc=0x41a0):
    todo, seen = [0x480], set()
    while todo:
        pc = todo.pop()
        if pc in seen:
            continue
        seen.add(pc)
        op = ops[pc]
        assert not re.search(r"\bUR(?:3[2-9]|4[0-3])\b", op), (hex(pc), op)
        branch = re.search(r"\bBRA (0x[0-9a-f]+)", op)
        if branch:
            todo.append(int(branch[1], 16))
        if op != "EXIT" and not op.startswith("BRA "):
            todo.append(pc + 16)
    assert exit_pc in seen and exit_pc + 16 not in seen
    return len(seen)


def patch(raw, start, ops, record, pipeline, delayed, descriptor_base=8):
    result = bytearray(raw)
    mappings, controls, windows, renames, touched = [], [], [], [], set()
    waves = record["scale_windows"]
    for pair in (waves[:2], waves[2:]):
        q = [[int(x, 16) for x in w["qgmma_pcs"]] for w in pair]
        waits = [int(w["wait_pc"], 16) for w in pair]
        old = list(range(q[0][0], waits[1] + 16, 16))
        encoded = {pc: bytearray(raw[start + pc:start + pc + 16]) for pc in old}
        texts = {pc: ops[pc] for pc in old}
        prep = [[list(range(group[j - 1] + 16, group[j], 16)) for j in range(1, 4)] for group in q]
        for groups in prep:
            for group in groups:
                assert [ops[p].split()[0] for p in group] == ["UIADD3", "UIADD3", "UMOV", "UMOV"]
        # Scale address preparation clobbers UR8..11. Q4 must have a private
        # descriptor even in the scale-only candidate.
        for half in range(2):
            for j, base in enumerate((32, 36, 40)):
                if not pipeline and j != 2:
                    continue
                for pc in prep[half][j]:
                    dest = int(re.match(r"\S+ UR(\d+),", ops[pc])[1])
                    assert descriptor_base <= dest < descriptor_base + 4
                    target = base + dest - descriptor_base
                    lo, hi = struct.unpack("<QQ", encoded[pc])
                    assert (lo >> 16) & 63 == dest
                    encoded[pc][:] = struct.pack("<QQ", (lo & ~(63 << 16)) | target << 16, hi)
                    texts[pc] = re.sub(r"^(\S+ )UR\d+", rf"\g<1>UR{target}", ops[pc])
                    renames.append({"pc": hex(pc), "from": f"UR{dest}", "to": f"UR{target}"})
                pc = q[half][j + 1]
                lo, hi = struct.unpack("<QQ", encoded[pc])
                assert (lo >> 24) & 63 == descriptor_base
                encoded[pc][:] = struct.pack("<QQ", (lo & ~(63 << 24)) | base << 24, hi)
                texts[pc] = ops[pc].replace(f"gdesc[UR{descriptor_base}]", f"gdesc[UR{base}]")
                renames.append({"pc": hex(pc), "from": f"gdesc[UR{descriptor_base}]", "to": f"gdesc[UR{base}]"})
        order = old[:]
        if pipeline:
            # First Q stays put. Prepare Q3 while Q2's new descriptor matures;
            # after Q2/Q3/Q4, reuse that group for the following K128 wave.
            moving = set(prep[0][1] + prep[0][2]) | {pc for group in prep[1] for pc in group}
            order = []
            for pc in old:
                if pc in moving:
                    continue
                if pc == q[0][1]:
                    order += prep[0][1]
                if pc == q[0][2]:
                    order += prep[0][2]
                order.append(pc)
                if pc in q[0][1:]:
                    order += prep[1][q[0].index(pc) - 1]
        if delayed:
            for half in range(2):
                q4 = q[half][-1]
                last_load = max(int(x["pc"], 16) for x in pair[half]["scale_loads"])
                # Keep next-wave reuse after its current descriptor is read.
                block = [q4] + (prep[1][2] if pipeline and half == 0 else [])
                order = [pc for pc in order if pc not in block]
                where = order.index(last_load) + 1
                order[where:where] = block
        assert sorted(order) == old and order[0] == old[0]
        pos = {pc: i for i, pc in enumerate(order)}
        # Moving instructions may cross only independent register operations.
        for i, left in enumerate(old):
            lr, lw = map(set, operands(texts[left]))
            for right in old[i + 1:]:
                if pos[left] > pos[right]:
                    rr, rw = map(set, operands(texts[right]))
                    # Repeated immediate high words are equal, so their WAW
                    # is harmless. Reaching-definition checks below cover uses.
                    same_constant = texts[left] == texts[right] and texts[left].startswith("UMOV ")
                    assert same_constant or not (lw & (rr | rw) or lr & rw), (hex(left), hex(right))
        before, live_before = trace(old, ops)
        after, live_after = trace(order, texts)
        assert before == after, next(((hex(pc), before[pc], after[pc]) for pc in old if before[pc] != after[pc]), None)
        assert all(live_after[r] == value for r, value in live_before.items()), "Changed live-out value"
        def stall(pc, original=False):
            word = raw[start + pc:start + pc + 16] if original else encoded[pc]
            return (struct.unpack("<QQ", word)[1] >> 41) & 15
        def set_stall(pc, value, reason):
            lo, hi = struct.unpack("<QQ", encoded[pc]); prior = stall(pc)
            assert 0 <= value <= 15
            encoded[pc][:] = struct.pack("<QQ", lo, (hi & ~(15 << 41)) | value << 41)
            controls.append({"source_pc": hex(pc), "pc": hex(old[pos[pc]]), "old_stall": prior,
                             "new_stall": value, "sass": texts[pc], "reason": reason})
        if pipeline:
            for groups in prep:
                for group in groups:
                    if stall(group[-1]) > 1:
                        set_stall(group[-1], 1, "Independent preparation replaces the old descriptor issue gap")
            # Retain the original compiler's definition-to-QGMMA spacing for
            # each descriptor word. These are static issue spacings, not a
            # public NVIDIA latency specification.
            for half in range(2):
                for group, consumer in zip(prep[half], q[half][1:]):
                    for producer in group:
                        required = sum(stall(pc, True) for pc in range(producer, consumer, 16))
                        actual = sum(stall(pc) for pc in order[pos[producer]:pos[consumer]])
                        if actual < required:
                            previous = order[pos[consumer] - 1]
                            set_stall(previous, stall(previous) + required - actual, "Retain original descriptor definition-to-use spacing")
        for new, origin in zip(old, order):
            result[start + new:start + new + 16] = encoded[origin]
            touched.add(new)
            mappings.append({"from_pc": hex(origin), "to_pc": hex(new), "sass": texts[origin]})
        for half, w in enumerate(pair):
            translate = lambda pc: hex(old[pos[int(pc, 16)]]) if int(pc, 16) in pos else pc
            updated = copy.deepcopy(w)
            updated.update(qgmma_pcs=[translate(pc) for pc in w["qgmma_pcs"]],
                           q4_pc=translate(w["q4_pc"]), wait_pc=translate(w["wait_pc"]),
                           fmul_pcs=[translate(pc) for pc in w["fmul_pcs"]],
                           descriptor_registers=[f"UR{descriptor_base}", "UR32" if pipeline else f"UR{descriptor_base}",
                                                 "UR36" if pipeline else f"UR{descriptor_base}", "UR40"],
                           scale_loads=[dict(x, pc=translate(x["pc"])) for x in w["scale_loads"]],
                           q4_after_last_scale_lds=delayed)
            assert int(updated['q4_pc'], 16) < min(int(x, 16) for x in updated['fmul_pcs'])
            windows.append(updated)
    for op in ops.values():
        for target in re.findall(r"(?:BRA|BSSY\s+B\d+,)\s+(0x[0-9a-f]+)", op):
            assert int(target, 16) not in touched
    differences = {i for i, (a, b) in enumerate(zip(raw, result)) if a != b}
    assert differences and differences <= {start + pc + i for pc in touched for i in range(16)}
    assert len(raw) == len(result)
    return bytes(result), mappings, controls, windows, renames, len(differences)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-package", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    source = args.source_package / "libgemm_kstage_original.so"
    raw = source.read_bytes(); assert sha(raw) == SOURCE_SHA
    manifest = json.loads((args.source_package / "patch.json").read_text())
    record = next(r for r in manifest["kernels"] if r["output_mode"] == 12)
    function = record["function"]
    matches = []
    for match in re.finditer(b"\x7fELF", raw):
        if match.start():
            matches.extend((match.start() + s[4], s[5]) for n, s in elf_sections(raw, match.start()) if n == ".text." + function)
    assert len(matches) == 1
    start, size = matches[0]
    text = subprocess.check_output(["cuobjdump", "--dump-sass", "--function", function, str(source)], text=True)
    ops = parse(text); reachable = consumer_register_check(ops)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "libgemm_kstage_original.so").write_bytes(raw)
    (args.out / "compiler.sass").write_text(text)
    original = copy.deepcopy(record); original['label'] = PREFIX + 'direct_desc'
    result = {"source_sha256": SOURCE_SHA, "source_compile_path": manifest['source_compile_path'],
              "libraries": {"libgemm_kstage_original.so": SOURCE_SHA}, "kernels": [original],
              "consumer_cfg_instructions_checked": reachable, "tail_kernels_unchanged": True,
              "all_other_kernels_identical": True, "lineinfo_note": "Original line tables; use PC mappings",
              "register_note": "Use consumer-dead UR32..43, no change to maximum UR or any R allocation"}
    candidates = [
        (False, True, 'v16_q4_after_lds', 'libgemm_kstage_q4_after_lds.so'),
        (True, False, 'v16_desc_pipeline', 'libgemm_kstage_desc_pipeline.so'),
        (True, True, 'v16_desc_pipeline_q4_after_lds', 'libgemm_kstage.so'),
    ]
    for pipeline, delayed, label, name in candidates:
        patched, mapping, controls, windows, renames, changes = patch(raw, start, ops, record, pipeline, delayed)
        (args.out / name).write_bytes(patched)
        text = subprocess.check_output(["cuobjdump", "--dump-sass", "--function", function, str(args.out / name)], text=True)
        after = parse(text); expected = {int(x['to_pc'], 16): x['sass'] for x in mapping}
        assert all(after[pc] == expected.get(pc, ops[pc]) for pc in ops)
        assert collections.Counter(op.split()[0] for op in ops.values()) == collections.Counter(op.split()[0] for op in after.values())
        (args.out / (label + '.sass')).write_text(text)
        r = copy.deepcopy(record)
        r.update(label=PREFIX + label, instructions=mapping, control_edits=controls,
                 scale_windows=windows, register_renames=renames, changed_bytes=changes)
        r['verified_sass'] = [dict(x, sass=after[int(x['pc'], 16)]) for x in r['verified_sass']]
        result['kernels'].append(r); result['libraries'][name] = sha(patched)
    result['result_sha256'] = result['libraries']['libgemm_kstage.so']
    for name in ('gemm_kstage.cu', 'gemm_kstage.h', 'tile_order.h', 'build.json', 'command.json'):
        shutil.copy2(args.source_package / name, args.out / name)
    (args.out / 'patch.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result['libraries'], indent=2))


if __name__ == '__main__':
    main()
