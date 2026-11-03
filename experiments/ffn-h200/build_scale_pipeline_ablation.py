"""Build two additional diagnostic controls for scale TMA and transpose.

V19 removes only the X-scale TMA and adjusts the barrier's expected bytes;
V20 additionally skips the X-scale transpose kernel. Both keep V16's runtime
scale, per-K FP32 accumulation, weight-scale preloading, and scratch allocation.
V17/V18/V21 peel the first two gate K iterations to keep their shared sink
instruction counts comparable. V21 retains the cross-task sink but skips
quantization and computes its checksum from all unquantized values.
"""
import hashlib
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUILD = ROOT / "artifacts/ffn-h200/builds/ffn-scale-pipeline-ablation-v4"


def once(s, old, new):
    assert s.count(old) == 1, (old, s.count(old))
    return s.replace(old, new, 1)


def main():
    source = (HERE / "ffn_ablation.cu").read_text()
    assert hashlib.sha256(source.encode()).hexdigest() == "bc324c66a5cb0da18d9cff97153358437466deb72b0b2c32e0ea5872ef41937f"
    s = once(source, "Variant == 15 || Variant == 16;", "Variant == 15 || Variant == 16 || Variant == 19 || Variant == 20;")
    s = once(s, "bool KeepQuant, bool OmitStore, class Tensor, class Coord>",
             "bool KeepQuant, bool OmitStore, bool SkipQuant, class Tensor, class Coord>")
    s = once(s, "const FfnArgs& a, uint32_t* probe) {\n  // 4 lane", """const FfnArgs& a, uint32_t* probe) {
  if constexpr (SkipQuant) {
    int row = tm * 128 + get<0>(coord(R * 2));
    if (row < a.m) {
      uint32_t check = 0;
#pragma unroll
      for (int c = 0; c < 16; ++c) {
        check ^= __float_as_uint(h(c * 4 + R * 2));
        check ^= __float_as_uint(h(c * 4 + R * 2 + 1));
      }
      uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(probe + threadIdx.x));
      asm volatile("st.volatile.shared.u32 [%0], %1;" : : "r"(addr), "r"(check) : "memory");
    }
  } else {
  // 4 lane""")
    s = once(s, "  }\n}\n// 0 单 tile 串行", "  }\n  }\n}\n// 0 单 tile 串行")
    assert s.count("(Variant == 18)>(pending") == 7
    s = s.replace("(Variant == 18)>(pending", "(Variant == 18), (Variant == 21)>(pending")
    s = once(s, "Variant == 17 || Variant == 18;", "Variant == 17 || Variant == 18 || Variant == 21;")
    s = once(s, "  pp.transaction_bytes = 32768 + 128 * sizeof(float);",
             "  pp.transaction_bytes = 32768 + ((Variant == 19 || Variant == 20) ? 0 : 128 * sizeof(float));")
    old = """          SM90_TMA_LOAD_2D::copy(&ts, b, static_cast<uint64_t>(TMA::CacheHintSm90::EVICT_NORMAL),
                                 sm.scale_x[s], tm * 128, k);"""
    new = """          if constexpr (Variant != 19 && Variant != 20)
            SM90_TMA_LOAD_2D::copy(&ts, b, static_cast<uint64_t>(TMA::CacheHintSm90::EVICT_NORMAL),
                                   sm.scale_x[s], tm * 128, k);"""
    assert s.count(old) == 2
    s = s.replace(old, new)
    assert s.count("if constexpr (Variant == 16)") == 2
    s = s.replace("if constexpr (Variant == 16)", "if constexpr (Variant == 16 || Variant == 19 || Variant == 20)")
    assert s.count("if constexpr (Variant >= 14 && Variant <= 16)") == 2
    s = s.replace("if constexpr (Variant >= 14 && Variant <= 16)",
                  "if constexpr ((Variant >= 14 && Variant <= 16) || Variant == 19 || Variant == 20)")
    s = once(s, """  transpose_x_scales<<<dim3((nk + 31) / 32, (a.m + 31) / 32), dim3(32, 8), 0, stream>>>(
      a.sx, transposed, a.m, nk, padded_m);""", """  if constexpr (Variant != 20)
    transpose_x_scales<<<dim3((nk + 31) / 32, (a.m + 31) / 32), dim3(32, 8), 0, stream>>>(
        a.sx, transposed, a.m, nk, padded_m);""")
    s = once(s, 'extern "C" int ffn_variant_count() { return 19; }',
             'extern "C" int ffn_variant_count() { return 22; }')
    s = once(s, "    default:\n      return cudaErrorInvalidValue;",
             "    case 19: return launch<19, true>(*a, stream); // no X-scale TMA\n"
             "    case 20: return launch<20, true>(*a, stream); // no X-scale TMA or transpose\n"
             "    case 21: return launch<21, true>(*a, stream); // no quant, same overlap and sink\n"
             "    default:\n      return cudaErrorInvalidValue;")
    # Peel the first two gate iterations in *both* quantization controls.
    # Otherwise ptxas can predicate the tiny no-quant sink on every K iteration.
    begin = "      for (int k = 0; k < nk; ++k) {\n        if (k % 256 == 0) load_weight_scales"
    finish = "\n      if constexpr (cross_overlap) {\n        if (has_pending && nk == 1)"
    start_index = s.index(begin)
    end_index = s.index(finish, start_index)
    original_loop = s[start_index:end_index]
    loop_head = "      for (int k = 0; k < nk; ++k) {\n"
    assert original_loop.startswith(loop_head) and original_loop.endswith("\n      }")
    body = original_loop[len(loop_head):-len("\n      }")]
    peeled = ("      if constexpr (Variant == 17 || Variant == 18 || Variant == 21) {\n"
              "        auto gate_step = [&](int k) {\n" + body + "\n        };\n"
              "        gate_step(0);\n"
              "        if (nk > 1) gate_step(1);\n"
              "        for (int k = 2; k < nk; ++k) gate_step(k);\n"
              "      } else {\n" + original_loop + "\n      }")
    s = s[:start_index] + peeled + s[end_index:]
    BUILD.mkdir(parents=True, exist_ok=False)
    (BUILD / "ffn_ablation.cu").write_text(s)
    for header in HERE.glob("*.h"):
        shutil.copy2(header, BUILD / header.name)
    cmd = ["/usr/local/cuda/bin/nvcc", "-std=c++17", "-O3", "-DNDEBUG", "-arch=sm_90a",
           "--expt-relaxed-constexpr", "--expt-extended-lambda", "-lineinfo", "--ptxas-options=-v,--warn-on-spills",
           "-Xcompiler=-fPIC", "-shared", "-I/home/tpy/reps/cutlass/include", "-I/home/tpy/reps/cutlass/tools/util/include",
           str(BUILD / "ffn_ablation.cu"), "-o", str(BUILD / "libffn.so"), "-lcuda"]
    started = time.monotonic()
    result = subprocess.run(cmd, env=dict(os.environ, CUDA_VISIBLE_DEVICES=""), text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    (BUILD / "compile.log").write_text(result.stdout)
    meta = {"command": cmd, "returncode": result.returncode, "seconds": time.monotonic() - started,
            "cutlass_commit": subprocess.check_output(["git", "-C", "/home/tpy/reps/cutlass", "rev-parse", "HEAD"], text=True).strip(),
            "nvcc": subprocess.check_output(["/usr/local/cuda/bin/nvcc", "--version"], text=True),
            "sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in BUILD.iterdir() if p.is_file()}}
    (BUILD / "build.json").write_text(json.dumps(meta, indent=2) + "\n")
    if result.returncode:
        print(result.stdout)
        raise SystemExit(result.returncode)
    for option, name in (("--dump-resource-usage", "resources.txt"), ("--dump-sass", "sass.txt")):
        (BUILD / name).write_text(subprocess.check_output(["/usr/local/cuda/bin/cuobjdump", option, str(BUILD / "libffn.so")], text=True))
    print("PASS", BUILD, "seconds", round(meta["seconds"], 2))


if __name__ == "__main__":
    main()
