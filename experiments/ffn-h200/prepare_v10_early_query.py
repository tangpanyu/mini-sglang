"""Package the stage-5 barrier-query comparison, preserving compiled source paths.

Run after build.py --early-barrier-query and the hash-bound scale SASS patch.
Both libraries retain LDS -> QGMMA4 -> FMUL scheduling. Only v10 is measured.
"""
import hashlib
import json
import re
import shutil
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
BUILDS = ROOT / "artifacts/ffn-h200/builds"


def main():
    out = BUILDS / "ffn-v10-stage5-early-query-compare-v1"
    out.mkdir(exist_ok=False)
    versions = {
        "stage5": "ffn-v10-sass-scale-interleave-stage5-v1",
        "earlyquery": "ffn-v10-early-barrier-query-stage5-interleaved-v1",
    }
    manifest = {"sha256": {}, "source_mounts": [], "versions": {},
                "scope": "v10; five stages; both retain scale/WGMMA SASS interleave",
                "early_query_changes": "consumer token is queried before current promotion; wait consumes token next K"}
    for label, name in versions.items():
        src = BUILDS / name
        patch = json.loads((src / "patch.json").read_text())
        library = src / "libffn_interleaved.so"
        digest = hashlib.sha256(library.read_bytes()).hexdigest()
        assert digest == patch["result_sha256"]
        shutil.copy2(library, out / f"libffn_{label}.so")
        source = out / label
        source.mkdir()
        for filename in ("ffn_ablation.cu", "ffn.h", "tile_order.h", "patch.json", "original-build.json"):
            shutil.copy2(src / filename, source / filename)
        shutil.copy2(src / "interleaved.sass", out / f"{label}.sass")
        build = json.loads((source / "original-build.json").read_text())
        assert hashlib.sha256((source / "ffn_ablation.cu").read_bytes()).hexdigest() == build["sha256"]["ffn_ablation.cu"]
        compiled_source = next(x for x in build["command"] if x.endswith("/ffn_ablation.cu"))
        manifest["source_mounts"].append({"directory": label, "compile_path": str(Path(compiled_source).parent)})
        manifest["sha256"][label] = digest
        manifest["versions"][label] = {"build": name, "source_sha256": build["sha256"]["ffn_ablation.cu"],
                                       "scale_instruction_mapping": patch["instructions"]}

    code = dict((int(pc, 16), op.strip()) for pc, op in re.findall(
        r"/\*([0-9a-f]+)\*/\s+(.*?)\s*;", (out / "earlyquery.sass").read_text()))
    gaps = []
    # The predicate survives the loop backedge; the header skips the fallback
    # wait if the previously queried phase has completed. Final K skips query.
    for query, backedge, use, wait in ((0x1470, 0x1620, 0xca0, 0xb10), (0x2e00, 0x31b0, 0x2830, 0x26a0)):
        assert "@P1 SYNCS.PHASECHK.TRANS64.TRYWAIT P0" in code[query]
        assert code[use].startswith("@P0 BRA")
        assert code[backedge].startswith("@!P1 BRA")
        between = [code[pc] for pc in range(query+16, backedge, 16)]
        assert all(not re.search(r"\bP0\b", op) for op in between)
        gaps.append({"query_pc": hex(query), "backedge_pc": hex(backedge),
                     "token_use_pc": hex(use), "scoreboard_wait_pc": hex(wait),
                     "ffma_before_backedge": sum(op.startswith("FFMA") for op in between)})
    assert [g["ffma_before_backedge"] for g in gaps] == [25, 57]
    manifest["early_query_sass"] = gaps
    (out / "comparison.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"out": str(out), "sha256": manifest["sha256"], "query_gaps": gaps}, indent=2))


if __name__ == "__main__":
    main()
