"""Instrument only task/epilogue boundaries of the pinned DeepGEMM kernel.

Mode 0 is the original kernel; mode 1 records eight timestamps per math warp
and task, exporting them only after all tasks. No installed source is changed.
"""
import argparse
import hashlib
import json
from pathlib import Path

from build_wgmma_scale_probe import COMMIT, HEADER

EVENTS = ["task_begin", "scales_ready", "k_loop_done", "previous_tma_read_done",
          "r2s_begin", "r2s_issued", "r2s_published", "tma_submitted"]


def generate(source: Path, out: Path):
    original = (source / HEADER).read_text()
    assert hashlib.sha256(original.encode()).hexdigest() == "fe9a88b1a2cca65beebb3ea6103bbb5224c448c3a27d8351de1e3fc4baff787e"
    text = original

    def replace(old, new):
        nonlocal text
        assert text.count(old) == 1, (old, text.count(old))
        text = text.replace(old, new)

    replace("namespace deep_gemm {", """namespace deep_gemm {
CUTLASS_DEVICE void r2s_probe_stamp(uint32_t* p, uint32_t lane) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(p));
    asm volatile("{ .reg .b32 t; .reg .pred q; setp.eq.u32 q, %1, 0; "
                 "mov.u32 t, %%clock; @q st.shared.u32 [%0], t; }"
                 :: "r"(addr), "r"(lane) : "memory");
}
""")
    replace("typename cd_dtype_t>", "typename cd_dtype_t, int ProbeMode>")
    replace("sm90_fp8_gemm_1d2d_impl(", "r2s_probe_impl(")
    replace("const __grid_constant__ cute::TmaDescriptor tensor_map_sfa) {",
            "const __grid_constant__ cute::TmaDescriptor tensor_map_sfa, uint32_t* trace, uint32_t unused_offset) {")
    replace("// Initialize barriers", """// This fixed launch has at most 12 tasks per CTA. Each math warp owns
    // 12 * 8 uint32 clocks after the original 216448 shared-memory bytes.
    auto trace_smem = reinterpret_cast<uint32_t*>(smem_buffer + 216448);
    uint32_t probe_task = 0;
    // Initialize barriers""")
    replace("            // Decide the number of scales B to load", """            auto stamp = [&](uint32_t event) {
                if constexpr (ProbeMode == 1) {
                    if (probe_task < 12)
                        r2s_probe_stamp(trace_smem + (warp_idx * 12 + probe_task) * 8 + event, lane_idx);
                }
            };
            stamp(0);
            // Decide the number of scales B to load""")
    replace("            // Accumulation for WGMMA or CUDA promotion",
            "            stamp(1);\n            // Accumulation for WGMMA or CUDA promotion")
    replace("            // TMA checks", "            stamp(2);\n            // TMA checks")
    replace("                cute::tma_store_wait<0>();\n            cutlass::arch::NamedBarrier::sync(kNumWGMMAStoreThreads, 1);",
            """                cute::tma_store_wait<0>();
            stamp(3);
            cutlass::arch::NamedBarrier::sync(kNumWGMMAStoreThreads, 1);
            stamp(4);""")
    replace("            cute::tma_store_fence();\n            cutlass::arch::NamedBarrier::sync(kNumWGMMAStoreThreads, 1);",
            """            stamp(5);
            cute::tma_store_fence();
            cutlass::arch::NamedBarrier::sync(kNumWGMMAStoreThreads, 1);
            stamp(6);""")
    replace("            __syncwarp();\n        }\n    }\n#else", """            __syncwarp();
            stamp(7);
            if constexpr (ProbeMode == 1) ++probe_task;
        }
        if constexpr (ProbeMode == 1) {
            __syncwarp();
            // Export once, after the last task, outside measured intervals.
            for (uint32_t i = lane_idx; i < min(probe_task, 12u) * 8; i += 32) {
                uint32_t task = i / 8, event = i % 8;
                trace[((blockIdx.x * 12 + task) * 8 + warp_idx) * 8 + event] =
                    trace_smem[warp_idx * 12 * 8 + i];
            }
        }
    }
#else""")
    out.mkdir(parents=True, exist_ok=True)
    (out / "probe_kernel.cuh").write_text(text)
    (out / "provenance.json").write_text(json.dumps({
        "repository": "https://github.com/deepseek-ai/DeepGEMM", "commit": COMMIT,
        "source": HEADER, "source_sha256": hashlib.sha256(original.encode()).hexdigest(),
        "patched_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "modes": {"0": "original", "1": "eight task and output boundary clocks"},
        "events": EVENTS, "trace_axes": ["cta", "task", "warp", "event"],
    }, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    generate(a.source, a.out)
