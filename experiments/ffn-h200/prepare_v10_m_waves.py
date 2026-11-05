"""Package the reviewed v10 M128/M256 libraries and their compiled sources."""
import hashlib
import argparse
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BUILDS = ROOT / "artifacts/ffn-h200/builds"
NAME = "ffn-v10-m128-vs-m256-waves-compare-v1"
VERSIONS = {
    "m128s5": "ffn-v10-early-barrier-query-stage5-interleaved-v1",
    "m128s4": "ffn-v10-m128-stage4-waves-interleaved-v1",
    "m256s4": "ffn-v10-m256-stage4-waves-interleaved-v1",
}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--revision", type=int, choices=(1, 2), default=2)
    args = p.parse_args()
    versions = dict(VERSIONS)
    if args.revision == 2:
        versions.update(m128s4="ffn-v10-m128-stage4-waves-interleaved-v2",
                        m256s4="ffn-v10-m256-stage4-waves-interleaved-v2")
    out = BUILDS / f"{NAME.removesuffix('-v1')}-v{args.revision}"
    out.mkdir(exist_ok=False)
    result = {"sha256": {}, "source_mounts": [], "versions": {},
              "action_order": ["m128s5", "m128s4", "m256s4", "m256s4", "m128s4", "m128s5"],
              "scope": "v10 GEMM+scale only; M128 old S5 versus same new wave skeleton M128/M256 S4"}
    for label, name in versions.items():
        src = BUILDS / name
        patch = json.loads((src / "patch.json").read_text())
        lib = src / "libffn_interleaved.so"
        digest = hashlib.sha256(lib.read_bytes()).hexdigest()
        assert digest == patch["result_sha256"]
        shutil.copy2(lib, out / f"libffn_{label}.so")
        dest = out / label
        dest.mkdir()
        build = json.loads((src / "original-build.json").read_text())
        sources = {}
        for file in src.iterdir():
            if file.suffix in (".cu", ".cuh", ".h"):
                digest_src = hashlib.sha256(file.read_bytes()).hexdigest()
                assert digest_src == build["sha256"][file.name]
                sources[file.name] = digest_src
                shutil.copy2(file, dest / file.name)
        for file in ("patch.json", "original-build.json"):
            shutil.copy2(src / file, dest / file)
        shutil.copy2(src / "interleaved.sass", out / f"{label}.sass")
        compiled = next(x for x in build["command"] if x.endswith("/ffn_ablation.cu"))
        result["sha256"][label] = digest
        result["source_mounts"].append({"directory": label, "compile_path": str(Path(compiled).parent)})
        code = {int(pc, 16): op.strip() for pc, op in re.findall(
            r"/\*([0-9a-f]+)\*/\s+(.*?)\s*;", (out / f"{label}.sass").read_text())}
        groups, window = [], []
        for pc, op in code.items():
            if op.startswith("WARPGROUP.ARRIVE"):
                window = []
            window.append((pc, op))
            if op.startswith("WARPGROUP.DEPBAR"):
                qs = [p for p, o in window if o.startswith("QGMMA")]
                fs = [p for p, o in window if o.startswith("FMUL")]
                assert len(qs) == 4 and len(fs) == 2 and max(qs) < min(fs), window
                groups.append({"qgmma_pcs": list(map(hex, qs)), "fmul_pcs": list(map(hex, fs)),
                               "wait_pc": hex(pc)})
        assert len(groups) == (4 if label == "m256s4" else 2)
        result["versions"][label] = {"build": name, "sources": sources, "groups": groups,
                                    "scale_instruction_mapping": patch["instructions"]}
    (out / "comparison.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({"build": str(out), "sha256": result["sha256"]}, indent=2))


if __name__ == "__main__":
    main()
