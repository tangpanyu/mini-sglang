"""Patch a pinned DeepGEMM header in an isolated build directory.

No installed DeepGEMM source or JIT cache is changed. Mode 0 retains its math;
mode 1 records each math warp's issue/commit/wait/scale boundaries. Mode 2
adds a one-time phase offset to WG1 at each output tile, without tracing.
"""
import argparse
import hashlib
import json
from pathlib import Path

COMMIT = "5081f8513af57e61696de4f4f04b0e707ffb503e"
HEADER = "deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh"


def generate(source: Path, out: Path):
    original = (source / HEADER).read_text()
    text = original

    def replace(old, new, count=1):
        nonlocal text
        assert text.count(old) == count, (old, text.count(old))
        text = text.replace(old, new)

    replace("namespace deep_gemm {", """namespace deep_gemm {
// Diagnostic clock reads: one lane per warp records to a warp-private shared
// region. SASS must be inspected to confirm the measured instruction order.
CUTLASS_DEVICE void scale_probe_stamp(uint32_t* p, uint32_t lane) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("{ .reg .b32 t; .reg .pred q; setp.eq.u32 q, %1, 0; "
                 "mov.u32 t, %%clock; @q st.shared.u32 [%0], t; }"
                 :: "r"(addr), "r"(lane) : "memory");
}
CUTLASS_DEVICE void scale_probe_stage_stamp(uint32_t* p, uint32_t lane) {
    // Duplicate the stage-level record during export, not inside the K loop.
    // Two predicated stores here caused ptxas to generate a divergent branch.
    scale_probe_stamp(p, lane);
}
""")
    replace("typename cd_dtype_t>", "typename cd_dtype_t, int ProbeMode>")
    replace("sm90_fp8_gemm_1d2d_impl(", "wgmma_scale_probe_impl(")
    replace("const __grid_constant__ cute::TmaDescriptor tensor_map_sfa) {",
            "const __grid_constant__ cute::TmaDescriptor tensor_map_sfa, uint32_t* trace, uint32_t offset_cycles) {")
    replace("// Initialize barriers", """// Trace storage follows the original dynamic shared allocation. Each math
    // warp owns a ring of [32 waves, 7 clock reads]; the last 16 K blocks
    // survive. No extra inter-warp barrier is used.
    auto trace_smem = reinterpret_cast<uint32_t*>(smem_buffer + 216448);
    uint32_t probe_task = 0;

    // Initialize barriers""")
    replace("            // Decide the number of scales B to load", """            if constexpr (ProbeMode == 1 || ProbeMode == 3)
                scale_probe_stamp(trace_smem + warp_idx * 231 + 224, lane_idx);
            // Decide the number of scales B to load""")
    replace("            cutlass::arch::NamedBarrier::sync(kNumMathThreads, 0);", """            if constexpr (ProbeMode == 1 || ProbeMode == 3)
                scale_probe_stamp(trace_smem + warp_idx * 231 + 225, lane_idx);
            cutlass::arch::NamedBarrier::sync(kNumMathThreads, 0);
            if constexpr (ProbeMode == 1 || ProbeMode == 3) {
                scale_probe_stamp(trace_smem + warp_idx * 231 + 226, lane_idx);
                // Unused task-header slots have defined values for memory checks.
                if (lane_idx < 4) trace_smem[warp_idx * 231 + 227 + lane_idx] = 0;
            }""")
    replace("            // Accumulation for WGMMA or CUDA promotion", """            if constexpr (ProbeMode == 2 || ProbeMode == 3) {
                if (math_wg_idx == 1) {
                    uint32_t begin = clock();
                    while (static_cast<uint32_t>(clock() - begin) < offset_cycles)
                        asm volatile("" ::: "memory");
                }
            }
            // Accumulation for WGMMA or CUDA promotion""")
    replace("                            // Commit WGMMA instructions", """                            auto stamp = [&](uint32_t event) {
                                if constexpr (ProbeMode == 1 || ProbeMode == 3)
                                    scale_probe_stamp(trace_smem + warp_idx * 231 + ((k_block_idx * 2 + local_idx) % 32) * 7 + event, lane_idx);
                            };
                            stamp(0);
                            // Commit WGMMA instructions""")
    replace("                            ptx::warpgroup_commit_batch();",
            "                            ptx::warpgroup_commit_batch();\n                            stamp(1);")
    replace("                            ptx::warpgroup_wait<0>();",
            "                            ptx::warpgroup_wait<0>();\n                            stamp(2);")
    replace("                                shifted_accum[i * 4 + 3] += (predicate ? scale_1_0 : scale_1_1) * accum[i * 4 + 3];\n                            }",
            """                                shifted_accum[i * 4 + 3] += (predicate ? scale_1_0 : scale_1_1) * accum[i * 4 + 3];
                            }
                            if constexpr (ProbeMode == 1 || ProbeMode == 3) {
                                #pragma unroll
                                for (uint32_t i = 0; i < WGMMA::kNumAccum; ++i)
                                    ptx::warpgroup_fence_operand(shifted_accum[i]);
                                stamp(3);
                            }""")
    replace("            // TMA checks", """            if constexpr (ProbeMode == 1 || ProbeMode == 3) {
                // Publish lane 0's shared writes to the other lanes that copy
                // this warp's records. Outside all measured inner intervals.
                __syncwarp();
                if (probe_task < 12) {
                    const uint32_t base = ((blockIdx.x * 12 + probe_task) * 8 + warp_idx) * 231;
                    for (uint32_t i = lane_idx; i < 231; i += 32) {
                        const auto src_i = i < 224 && (i / 7) % 2 == 1 && i % 7 >= 4 ? i - 7 : i;
                        trace[base + i] = trace_smem[warp_idx * 231 + src_i];
                    }
                }
                ++probe_task;
            }

            // TMA checks""")
    replace("                        // Read B scales", """                        auto stage_stamp = [&](uint32_t event) {
                            if constexpr (ProbeMode == 1 || ProbeMode == 3)
                                scale_probe_stage_stamp(trace_smem + warp_idx * 231 + ((k_block_idx * 2) % 32) * 7 + event, lane_idx);
                        };
                        stage_stamp(4);
                        // Read B scales""")
    replace("                        full_barriers[stage_idx]->wait(phase);",
            "                        stage_stamp(5);\n                        full_barriers[stage_idx]->wait(phase);\n                        stage_stamp(6);")
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe_kernel.cuh").write_text(text)
    (out / "provenance.json").write_text(json.dumps({
        "repository": "https://github.com/deepseek-ai/DeepGEMM",
        "commit": COMMIT, "source": HEADER,
        "source_sha256": hashlib.sha256(original.encode()).hexdigest(),
        "patched_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "modes": {"0": "original math", "1": "per-warp clocks",
                  "2": "WG1 phase offset", "3": "phase offset and clocks"},
    }, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    generate(a.source, a.out)
