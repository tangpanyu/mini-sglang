"""Generate an FFN ablation source from the recorded diagnostic baseline.

The generated kernel is diagnostic only; variants that skip work deliberately
do not implement the full FFN.  See ffn_ablation.cu for their definitions.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "artifacts/ffn-h200/builds/quant-shared-sink-v1/ffn.cu"
DEST = Path(__file__).with_name("ffn_ablation.cu")


def replace_once(s, old, new):
    assert s.count(old) == 1, (old, s.count(old))
    return s.replace(old, new, 1)


def main():
    import hashlib

    s = SOURCE.read_text()
    assert hashlib.sha256(s.encode()).hexdigest() == "94ee1e5808914394e33890adc6ffc47cdf011e2f3d246c44a6ef70e526689c0e"
    s = "// Generated diagnostic kernel; see make_ffn_ablation.py.\n" + s
    s = replace_once(s, "template <int Stages = 3>\nstruct Config {",
        "template <int Stages = 5>\nstruct Config {\n  static constexpr int kStages = Stages;")
    s = replace_once(s, "fused_ffn<Variant, 3, Packed, decltype(tx), decltype(tg)>",
        "fused_ffn<Variant, C::kStages, Packed, decltype(tx), decltype(tg)>")
    s = replace_once(s, "using namespace cute;", """// Diagnostic switch: query the next full barrier before promoting this K group.
// Kept opt-in until the emitted schedule and H200 comparison are validated.
#ifndef FFN_EARLY_BARRIER_QUERY
#define FFN_EARLY_BARRIER_QUERY 0
#endif
#ifndef FFN_DEEPGEMM_SCALE_ORDER
#define FFN_DEEPGEMM_SCALE_ORDER 0
#endif
// DeepGEMM 5081f85: read B scales before the full wait and A scales before
// WGMMA. Keep the loads explicit; ptxas still determines machine scheduling.
// Schedule reference and upstream MIT license: SOURCES.md.
__device__ __forceinline__ float load_scale_shared(const float* ptr) {
  float value;
  asm volatile("ld.shared.f32 %0, [%1];"
               : "=f"(value) : "l"(__cvta_generic_to_shared(ptr)));
  return value;
}
using namespace cute;""")
    # Scope this experiment to v10; all other diagnostic variants keep their wait.
    s = replace_once(s, "  using Pipeline = typename C::Pipeline;",
        "  using Pipeline = typename C::Pipeline;\n"
        "  constexpr bool early_query = FFN_EARLY_BARRIER_QUERY && Variant == 10;\n"
        "  constexpr bool deepgemm_scale_order = FFN_DEEPGEMM_SCALE_ORDER && Variant == 10;")
    s = replace_once(s, "    typename Pipeline::PipelineState state;",
        "    typename Pipeline::PipelineState state;\n"
        "    cutlass::ConsumerToken next_full{cutlass::BarrierStatus::WaitAgain};")
    assert s.count("      clear(acc);\n      for (int k = 0; k < nk; ++k) {") == 2
    s = s.replace("      clear(acc);\n      for (int k = 0; k < nk; ++k) {",
        "      clear(acc);\n"
        "      next_full = {cutlass::BarrierStatus::WaitAgain};\n"
        "      for (int k = 0; k < nk; ++k) {")
    assert s.count("        pipe.consumer_wait(state);") == 2
    s = s.replace("        pipe.consumer_wait(state);",
        "        if constexpr (early_query) pipe.consumer_wait(state, next_full);\n"
        "        else pipe.consumer_wait(state);")
    assert s.count("        pipe.consumer_release(state);\n        ++state;") == 2
    s = s.replace("        pipe.consumer_release(state);\n        ++state;",
        "        pipe.consumer_release(state);\n        ++state;\n"
        "        if constexpr (early_query) {\n"
        "          // Current part/scales are in registers; state now names the next K.\n"
        "          // Never query beyond this gate/up loop, including nk == 1.\n"
        "          next_full = pipe.consumer_try_wait(state, k + 1 == nk);\n"
        "        }")
    s = replace_once(s,
        "template <int R, bool Packed, bool GuardStore, bool KeepQuant, class Tensor, class Coord>",
        "template <int R, bool Packed, bool GuardStore, bool KeepQuant, bool OmitStore, class Tensor, class Coord>")
    s = replace_once(s, "    if (threadIdx.x % 4 == 0) {\n      if constexpr (GuardStore)",
        "    if constexpr (!OmitStore) if (threadIdx.x % 4 == 0) {\n      if constexpr (GuardStore)")
    s = replace_once(s, "        if constexpr (GuardStore) {\n          // Optional output",
        "        if constexpr (OmitStore) {\n          // Checksum below keeps every conversion live without a global store.\n        } else if constexpr (GuardStore) {\n          // Optional output")
    s = replace_once(s, "  constexpr bool silu_overlap = Variant != 0 && Variant != 6 && Variant != 10;\n  constexpr bool cross_overlap = Variant == 3 || Variant == 8 || Variant == 11;",
        "  constexpr bool bare = Variant == 10 || Variant == 14 || Variant == 15 || Variant == 16;\n"
        "  constexpr bool no_silu = bare || Variant == 12;\n"
        "  constexpr bool silu_overlap = Variant != 0 && Variant != 6 && !no_silu;\n"
        "  constexpr bool cross_overlap = Variant == 3 || Variant == 8 || Variant == 11 || Variant == 17 || Variant == 18;")
    for r in (0, 1):
        old = f"quant_row<{r}, Packed, (Variant == 8 || Variant == 11), (Variant == 11)>"
        new = (f"quant_row<{r}, Packed, (Variant == 8 || Variant == 11), "
               f"(Variant == 11 || Variant == 17 || Variant == 18), (Variant == 18)>")
        assert s.count(old) == (3 if r == 0 else 4)
        s = s.replace(old, new)
    for kind in ("g", "u"):
        old = (f"        float ws = sm.scale_{kind}[k % 256];\n"
               "        float sf0 = sm.scale_x[s][get<0>(coord(0))] * ws;\n"
               "        float sf1 = sm.scale_x[s][get<0>(coord(2))] * ws;")
        new = ("        float sf0, sf1;\n"
               "        if constexpr (Variant == 16) {\n"
               "          sf0 = a.limit; sf1 = a.limit;  // runtime constant; preserve FP32 FMA\n"
               "        } else {\n"
               f"          float ws = sm.scale_{kind}[k % 256];\n"
               "          sf0 = sm.scale_x[s][get<0>(coord(0))] * ws;\n"
               "          sf1 = sm.scale_x[s][get<0>(coord(2))] * ws;\n"
               "        }")
        s = replace_once(s, old, new)
    old = """#pragma unroll
        for (int i = 0; i < size(acc); ++i) {
          acc(i) = fmaf(part(i), i % 4 < 2 ? sf0 : sf1, acc(i));
        }"""
    new = """        // Retain both scale loads and multiplications in the no-FMA control.
        // This adds one shared store per thread and K group to all three tests.
        if constexpr (Variant >= 14 && Variant <= 16) {
          float scale_check = sf0 + sf1;
          uint32_t check_addr = static_cast<uint32_t>(
              __cvta_generic_to_shared(sm.quant_probe + threadIdx.x));
          asm volatile("st.volatile.shared.f32 [%0], %1;"
                       : : "r"(check_addr), "f"(scale_check) : "memory");
#pragma unroll
          for (int i = 0; i < size(acc); ++i) asm volatile("" : : "f"(part(i)));
        }
#pragma unroll
        for (int i = 0; i < size(acc); ++i) {
          if constexpr (Variant == 15) acc(i) = part(i);
          else acc(i) = fmaf(part(i), i % 4 < 2 ? sf0 : sf1, acc(i));
        }"""
    assert s.count(old) == 2
    s = s.replace(old, new)
    s = s.replace("Variant == 9 || Variant == 10", "Variant == 9 || Variant == 12 || Variant == 13 || bare")
    s = replace_once(s, "        if constexpr (Variant == 9) {\n#pragma unroll\n          for (int i = 0; i < size(acc); ++i) pending",
        "        if constexpr (!bare) {\n#pragma unroll\n          for (int i = 0; i < size(acc); ++i) pending")
    s = replace_once(s, "        if constexpr (Variant == 10) {\n#pragma unroll", "        if constexpr (bare) {\n#pragma unroll")
    s = replace_once(s, "      if constexpr (!silu_overlap && Variant != 6 && Variant != 10)",
        "      if constexpr (!silu_overlap && Variant != 6 && !no_silu)")
    s = replace_once(s, "        if constexpr (Variant == 9) {\n#pragma unroll\n          for (int i = 0; i < size(acc); ++i) {\n            float u",
        "        if constexpr (Variant == 9 || Variant == 12) {\n#pragma unroll\n          for (int i = 0; i < size(acc); ++i) {\n            float u")
    s = replace_once(s, "        if (a.debug_u) {\n#pragma unroll",
        "        if constexpr (Variant == 13) {\n#pragma unroll\n          for (int i = 0; i < size(acc); ++i) {\n            asm volatile(\"\" : : \"f\"(pending(i)), \"f\"(acc(i)));\n          }\n        }\n        if (a.debug_u) {\n#pragma unroll")
    s = replace_once(s, "        if constexpr (Variant == 9) {\n          if (a.debug_h)",
        "        if constexpr (!bare) {\n          if (a.debug_h)")
    s = replace_once(s, "Variant != 6 && Variant != 9 && Variant != 10)",
        "Variant != 6 && Variant != 9 && Variant != 12 && Variant != 13 && !bare)")
    s = replace_once(s, 'extern "C" int ffn_variant_count() { return 12; }',
        'extern "C" int ffn_variant_count() { return 19; }')
    s = replace_once(s, "    default:", """    case 12: return launch<12, true>(*a, stream); // no SiLU, keep multiply
    case 13: return launch<13, true>(*a, stream); // SiLU, no multiply
    case 14: return launch<14, true>(*a, stream); // scaled FFMA control
    case 15: return launch<15, true>(*a, stream); // same K groups, no FFMA
    case 16: return launch<16, true>(*a, stream); // runtime scale, FFMA retained
    case 17: return launch<17, true>(*a, stream); // quant + checksum + output
    case 18: return launch<18, true>(*a, stream); // same quant + checksum, no output
    default:""")
    # Match DeepGEMM's source load/wait boundaries in both independent GEMMs.
    # Weight scales are stable after load_weight_scales' consumer barrier;
    # activation scales may only be read after the TMA full wait has completed.
    for kind, refill in (("g", "if (k % 256 == 0)"),
                         ("u", "if (nk > 256 && k % 256 == 0)")):
        anchor = f"        {refill} load_weight_scales(sm, tn, k, nk, a);"
        s = replace_once(s, anchor, anchor + "\n"
            "        float early_ws, early_x0, early_x1;\n"
            "        if constexpr (deepgemm_scale_order)\n"
            f"          early_ws = load_scale_shared(&sm.scale_{kind}[k % 256]);")
    anchor = "        int s = state.index();\n        mma.accumulate_ = GMMA::ScaleOut::Zero;"
    assert s.count(anchor) == 2
    s = s.replace(anchor, """        int s = state.index();
        if constexpr (deepgemm_scale_order) {
          early_x0 = load_scale_shared(&sm.scale_x[s][get<0>(coord(0))]);
          early_x1 = load_scale_shared(&sm.scale_x[s][get<0>(coord(2))]);
        }
        mma.accumulate_ = GMMA::ScaleOut::Zero;""")
    # State the observed DeepGEMM machine order explicitly: use the scales
    # after the first WGMMA, before the remaining three submissions. Explicit
    # PTX multiplication retains two rounded products rather than contraction.
    anchor = "        mma.accumulate_ = GMMA::ScaleOut::Zero;"
    assert s.count(anchor) == 2
    s = s.replace(anchor, "        float sf0, sf1;\n" + anchor)
    assert s.count("        warpgroup_commit_batch();\n        float sf0, sf1;") == 2
    s = s.replace("        warpgroup_commit_batch();\n        float sf0, sf1;",
                  "        warpgroup_commit_batch();")
    anchor = "          mma.accumulate_ = GMMA::ScaleOut::One;"
    assert s.count(anchor) == 2
    s = s.replace(anchor, anchor + "\n"
        "          if constexpr (deepgemm_scale_order) {\n"
        "            if (kk == 0) {\n"
        "              asm volatile(\"mul.f32 %0, %1, %2;\"\n"
        "                           : \"=f\"(sf0) : \"f\"(early_x0), \"f\"(early_ws));\n"
        "              asm volatile(\"mul.f32 %0, %1, %2;\"\n"
        "                           : \"=f\"(sf1) : \"f\"(early_x1), \"f\"(early_ws));\n"
        "            }\n"
        "          }")
    anchor = "        if constexpr (Variant == 16) {\n          sf0 = a.limit;"
    assert s.count(anchor) == 2
    s = s.replace(anchor, "        if constexpr (deepgemm_scale_order) {\n"
        "          // Products were calculated between the first two WGMMA calls.\n"
        "        } else if constexpr (Variant == 16) {\n          sf0 = a.limit;")
    # Opt-in v10 M-wave experiment; existing variants keep their compiled path.
    s = replace_once(s, "#include <cstdint>", "#include <cstdint>\n#include <type_traits>\n"
        "#ifndef FFN_V10_BLOCK_M\n#define FFN_V10_BLOCK_M 0\n#endif\n"
        "#ifndef FFN_V10_STAGES\n#define FFN_V10_STAGES 4\n#endif")
    s = replace_once(s, "  static constexpr int kStages = Stages;",
        "  static constexpr int kStages = Stages, kBlockM = 128;")
    s = replace_once(s, "  using Mma =", "  using LayoutW = LayoutX;\n  using Mma =")
    s = replace_once(s, "template <class Layout>\nauto make_load",
        '#include "ffn_v10_waves.cuh"\n\ntemplate <class Layout>\nauto make_load')
    s = replace_once(s, "  using C = Config<>;", """  using C = std::conditional_t<Variant == 10 && FFN_V10_BLOCK_M != 0,
      V10WaveConfig<(FFN_V10_BLOCK_M ? FFN_V10_BLOCK_M : 128), FFN_V10_STAGES>, Config<>>;""")
    s = replace_once(s, """  auto tx = make_load(a.x, a.m, a.d, layout), tg = make_load(a.wg, a.n, a.d, layout),
       tu = make_load(a.wu, a.n, a.d, layout);
  auto kernel = fused_ffn<Variant, C::kStages, Packed, decltype(tx), decltype(tg)>;""", """  auto weight_layout = typename C::LayoutW{}(_, _, 0);
  auto tx = make_load(a.x, a.m, a.d, layout);
  auto tg = make_load(a.wg, a.n, a.d, weight_layout);
  auto tu = make_load(a.wu, a.n, a.d, weight_layout);
  auto kernel = [&] {
    if constexpr (Variant == 10 && FFN_V10_BLOCK_M != 0)
      return fused_ffn_v10_waves<C::kBlockM, C::kStages, decltype(tx), decltype(tg)>;
    else return fused_ffn<Variant, C::kStages, Packed, decltype(tx), decltype(tg)>;
  }();""")
    s = replace_once(s, "cuuint32_t box[2] = {128, 1}", "cuuint32_t box[2] = {C::kBlockM, 1}")
    s = replace_once(s, "int tasks = ((a.m + 127) / 128) * (a.n / 128), blocks = tasks;",
        "int tasks = ((a.m + C::kBlockM - 1) / C::kBlockM) * (a.n / 128), blocks = tasks;")
    DEST.write_text(s)
    print(DEST)


if __name__ == "__main__":
    main()
