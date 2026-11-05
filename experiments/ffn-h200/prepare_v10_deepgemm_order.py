"""Verify and package the DeepGEMM scale-order experiment, without a GPU."""
import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

from patch_v10_scale_sass import elf_sections


ROOT = Path(__file__).resolve().parents[2]
BUILDS = ROOT / "artifacts/ffn-h200/builds"
PREFIX = "_Z9fused_ffnILi10ELi5ELb1"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def device_text(path):
    raw = path.read_bytes()
    result = {}
    for m in re.finditer(b"\x7fELF", raw):
        if not m.start():
            continue
        for name, section in elf_sections(raw, m.start()):
            if name.startswith(".text."):
                start = m.start() + section[4]
                assert name not in result
                result[name] = raw[start:start + section[5]]
    assert result
    return result


def code(sass):
    return {int(pc, 16): op.strip() for pc, op in
            re.findall(r"/\*([0-9a-f]+)\*/\s+(.*?)\s*;", sass)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--candidate-build", default="ffn-v10-deepgemm-scale-order-stage5-v3")
    p.add_argument("--out", default="ffn-v10-stage5-deepgemm-order-compare-v1")
    args = p.parse_args()
    out = BUILDS / args.out
    out.mkdir(exist_ok=False)
    old = BUILDS / "ffn-v10-stage5-early-query-compare-v1"
    old_meta = json.loads((old / "comparison.json").read_text())
    candidate = BUILDS / args.candidate_build
    build = json.loads((candidate / "build.json").read_text())
    assert build["returncode"] == 0
    assert "-DFFN_EARLY_BARRIER_QUERY=1" in build["command"]
    assert "-DFFN_DEEPGEMM_SCALE_ORDER=1" in build["command"]
    assert sha(candidate / "libffn.so") == build["sha256"]["libffn.so"]
    assert sha(old / "libffn_earlyquery.so") == old_meta["sha256"]["earlyquery"]
    for name in ("ffn_ablation.cu", "ffn.h", "tile_order.h"):
        assert sha(candidate / name) == build["sha256"][name]
    shutil.copy2(old / "libffn_earlyquery.so", out / "libffn_earlyquery.so")
    shutil.copytree(old / "earlyquery", out / "earlyquery")
    shutil.copy2(old / "earlyquery.sass", out / "earlyquery.sass")
    shutil.copy2(candidate / "libffn.so", out / "libffn_dgorder.so")
    (out / "dgorder").mkdir()
    for name in ("ffn_ablation.cu", "ffn.h", "tile_order.h", "build.json", "compile.log", "resources.txt"):
        shutil.copy2(candidate / name, out / "dgorder" / name)
    sass = "Function : " + next(s for s in (candidate / "sass.txt").read_text().split("Function : ")
                               if s.startswith(PREFIX))
    (out / "dgorder.sass").write_text(sass)
    ops = code(sass)
    q = [pc for pc, op in ops.items() if op.startswith("QGMMA")]
    mul = [pc for pc, op in ops.items() if op.startswith("FMUL")]
    loads = [pc for pc, op in ops.items() if op.startswith("LDS")]
    arrive = [pc for pc, op in ops.items() if op == "WARPGROUP.ARRIVE"]
    waits = [pc for pc, op in ops.items() if op.startswith("WARPGROUP.DEPBAR")]
    assert (len(q), len(mul), len(loads), len(arrive), len(waits)) == (8, 4, 6, 2, 2)
    groups = []
    for i, kind in enumerate(("gate", "up")):
        ordered = loads[3*i:3*i+3] + [arrive[i], q[4*i]] + mul[2*i:2*i+2] + q[4*i+1:4*i+4] + [waits[i]]
        assert ordered == sorted(ordered), (kind, [hex(pc) for pc in ordered])
        assert "RZ, !UPT" in ops[q[4*i]] and "gsb0" in ops[q[4*i+3]]
        assert any(op.startswith("SYNCS.PHASECHK") for pc, op in ops.items()
                   if loads[3*i] < pc < loads[3*i+1]), "Weight load must precede the fallback full query"
        groups.append({"kind": kind, "instructions": {hex(pc): ops[pc] for pc in ordered}})
    before = device_text(out / "libffn_earlyquery.so")
    after = device_text(out / "libffn_dgorder.so")
    assert before.keys() == after.keys()
    changed = [n for n in before if before[n] != after[n]]
    assert len(changed) == 1 and changed[0].startswith(".text." + PREFIX), changed
    prior_mount = next(m for m in old_meta["source_mounts"] if m["directory"] == "earlyquery")
    source_path = Path(next(s for s in build["command"] if s.endswith("/ffn_ablation.cu")))
    manifest = {
        "scope": "v10 gate/up GEMM plus scales; five stages; early barrier query in both versions",
        "sha256": {label: sha(out / f"libffn_{label}.so") for label in ("earlyquery", "dgorder")},
        "source_mounts": [prior_mount, {"directory": "dgorder", "compile_path": str(source_path.parent)}],
        "versions": {"earlyquery": old_meta["versions"]["earlyquery"],
                     "dgorder": {"build": args.candidate_build, "source_sha256": build["sha256"]["ffn_ablation.cu"]}},
        "candidate_sass_groups": groups,
        "changed_device_functions": changed,
        "device_function_count": len(before),
        "candidate_uses_binary_patch": False,
        "reference_sass": "artifacts/ffn-h200/evidence/deepgemm-r2s-v1-local-preflight/deepgemm-from-comparison-ncu.sass",
        "limits": "Matches the scale load/use boundaries and QGMMA/FMUL order; tile shape and descriptor preparation remain those of the FFN kernel.",
    }
    (out / "comparison.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"out": str(out), "sha256": manifest["sha256"], "groups": groups}, indent=2))


if __name__ == "__main__":
    main()
