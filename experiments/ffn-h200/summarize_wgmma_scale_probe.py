"""Summarize clock intervals without equating pending WGMMA with busy cycles."""
import argparse
import json
import re
from pathlib import Path

import numpy as np


def stats(v):
    v = np.asarray(v).reshape(-1)
    return {"count": len(v), "median": float(np.median(v)), "mean": float(np.mean(v)),
            "p10": float(np.percentile(v, 10)), "p90": float(np.percentile(v, 90))}


def summarize(path):
    raw = np.load(path)["clocks"]
    header = None
    extended = raw.shape[-1] == 7
    if extended:
        header, raw = raw[..., 32, :3], raw[..., :32, :]
    # uint32 subtraction removes wraparound; only compare clocks inside one CTA.
    relative = (raw - raw[..., :1, :1, :1]).astype(np.int32).astype(np.int64)
    valid = np.all(raw != 0, axis=(-1, -2, -3))
    valid[..., 0] = False  # exclude startup tile
    data = relative[valid]
    assert data.shape[1:] == ((8,32,7) if extended else (8,64,4)), data.shape
    order = [4,5,6,0,1,2,3] if extended else [0,1,2,3]
    assert (np.diff(data[..., order], axis=-1) >= 0).all(), "clock events reordered or wrap invalid"
    # Avoid the first/last K group as well as the initial output tile.
    begin_wave, end_wave = (0,30) if extended else (4,60)
    steady = data[:, :, begin_wave:end_wave, :]
    result = {"valid_tiles": int(valid.sum()), "steady_waves": [begin_wave, end_wave]}
    for name, first, last in (("issue", 0, 1), ("post_commit_wait", 1, 2),
                              ("issue_through_wait", 0, 2), ("scale_region", 2, 3)):
        result[name] = stats(steady[..., last]-steady[..., first])
    result["scale_wave0"] = stats(steady[:, :, ::2, 3]-steady[:, :, ::2, 2])
    result["scale_wave1_including_stage_release"] = stats(steady[:, :, 1::2, 3]-steady[:, :, 1::2, 2])
    result["wave_period"] = stats(steady[:, :, 1:, 0]-steady[:, :, :-1, 0])
    if extended:
        k0, k1 = steady[:,:,::2], steady[:,:,1::2]
        result["B_scale_LDS_issue_region"] = stats(k0[...,5]-k0[...,4])
        result["input_TMA_wait_region"] = stats(k0[...,6]-k0[...,5])
        result["A_scale_LDS_wave0_and_preparation"] = stats(k0[...,0]-k0[...,6])
        result["A_scale_LDS_wave1_and_preparation"] = stats(k1[...,0]-k0[...,3])
        preparation = (k0[...,5]-k0[...,4])+(k0[...,0]-k0[...,6])+(k1[...,0]-k0[...,3])
        result["scale_loading_preparation_per_wave"] = stats(preparation/2)
        scale = (k0[...,3]-k0[...,2])+(k1[...,3]-k1[...,2])
        result["scale_load_and_compute_per_wave"] = stats((preparation+scale)/2)
        result["loop_advance_after_wave1"] = stats(k0[:,:,1:,4]-k1[:,:,:-1,3])
        head = header[valid]
        result["B_scale_global_preload_and_barrier_per_tile"] = stats((head[...,2]-head[...,0]).astype(np.uint32))
        result["B_scale_global_preload_and_barrier_loading_warp1"] = stats((head[:,1,2]-head[:,1,0]).astype(np.uint32))
        # Verify that the segments partition the K loop without double counting.
        total = k0[:,:,1:,4]-k0[:,:,:-1,4]
        parts = preparation[:,:,:-1]+scale[:,:,:-1] + (k0[...,6]-k0[...,5])[:,:,:-1]
        parts += ((k0[...,2]-k0[...,0])+(k1[...,2]-k1[...,0]))[:,:,:-1]
        parts += k0[:,:,1:,4]-k1[:,:,:-1,3]
        assert np.array_equal(total,parts), "timing partition mismatch"
        result["K_iteration_cycles"] = stats(total)
    # Conservative observed overlap: all four warps of the other WG have passed
    # commit, and none has passed wait. This is a pending interval, NOT a direct
    # hardware active-cycle measurement or a proof of the size of a speedup.
    covered, total = 0, 0
    for offset in range(0,len(data),64):
        batch = data[offset:offset+64]
        for wg in range(2):
            other = batch[:,4*(1-wg):4*(2-wg)]
            begin = other[...,1].max(axis=1)[:,None,None,:]
            end = other[...,2].min(axis=1)[:,None,None,:]
            own = batch[:,wg*4:(wg+1)*4,begin_wave:end_wave]
            left, right = own[...,2,None], own[...,3,None]
            total += (right-left).sum()
            covered += np.maximum(0,np.minimum(right,end)-np.maximum(left,begin)).sum()
    result["scale_region_overlap_other_wg_pending_pct"] = 100*float(covered)/float(total)
    result["overlap_scope"] = "all four other-WG warps between their commit and wait timestamps; not Tensor pipe busy cycles"
    return result, data


def plot(data, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    # Fixed representative CTA/task, not a hand-picked best overlap example.
    tile = data[0]
    first, last = 16, 22
    extended = tile.shape[-1] == 7
    origin = tile[:, first, 4 if extended else 0].min()
    fig, ax = plt.subplots(figsize=(13, 4))
    colors = ["#68a3d9", "#20639b", "#ec9e24"]
    labels = ["WGMMA issue", "Post-commit wait", "Scale region"]
    for warp in range(8):
        for wave in range(first, last):
            times = tile[warp, wave]-origin
            for phase in range(3):
                ax.broken_barh([(times[phase], times[phase+1]-times[phase])],
                               (7-warp-.35, .7), facecolors=colors[phase],
                               label=labels[phase] if warp == 0 and wave == first else None)
            if extended:
                reads = [(tile[warp,wave,4],tile[warp,wave,5]),
                         (tile[warp,wave,6],tile[warp,wave,0])] if wave % 2 == 0 else [
                             (tile[warp,wave-1,3],tile[warp,wave,0])]
                ax.broken_barh([(a-origin,b-a) for a,b in reads],
                               (7-warp-.35,.7),facecolors="#4a9c76",
                               label="Scale S2R + address setup" if warp == 0 and wave == first else None)
    ax.set_yticks(range(8), [f"WG{w//4} warp{w%4}" for w in range(7,-1,-1)])
    ax.set_ylim(-.7,8.4)
    ax.set_xlabel("SM clock cycles (relative, instrumented kernel)")
    ax.set_title("DeepGEMM: two math warp groups, six consecutive WGMMA waves")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.01), ncol=4, fontsize=9)
    ax.grid(axis="x", alpha=.2)
    fig.tight_layout()
    fig.savefig(output, dpi=170)
    fig.savefig(output.with_suffix(".svg"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("evidence", type=Path)
    p.add_argument("--sass", type=Path)
    a = p.parse_args()
    result = {}
    for trace in sorted(a.evidence.glob("probe-trace-*.npz")):
        result[trace.stem], data = summarize(trace)
        plot(data, trace.with_suffix(".png"))
    if a.sass:
        reports = {}
        for body in a.sass.read_text().split("Function : ")[1:]:
            if match := re.search(r"ELi([0-3])EE", body.splitlines()[0]):
                mode = int(match.group(1))
                lines = [s for s in body.splitlines() if re.search(r"/\*[0-9a-f]+\*/", s)]
                clocks = [i for i,s in enumerate(lines) if "SR_CLOCKLO" in s]
                intervals = []
                for i,j in zip(clocks,clocks[1:]):
                    counts = {op: sum(op in s for s in lines[i:j])
                              for op in ("QGMMA", "FFMA", "FMUL", "WARPGROUP.DEPBAR", "STS", "LDS")}
                    intervals.append(dict(pc=lines[i].strip(), counts=counts))
                if mode in (1,3):
                    for opcode, expected in (("QGMMA",4),("FFMA",64),("WARPGROUP.DEPBAR",1)):
                        groups = [x["counts"][opcode] for x in intervals if x["counts"][opcode]]
                        assert groups == [expected]*16, (mode,opcode,groups)
                reports[str(mode)] = {"clock_reads": len(clocks), "intervals": intervals}
        result["sass"] = reports
    (a.evidence/"analysis.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps({k:v for k,v in result.items() if k != "sass"}, indent=2))


if __name__ == "__main__":
    main()
