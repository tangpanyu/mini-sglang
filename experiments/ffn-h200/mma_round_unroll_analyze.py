"""Check operation counts and summarize a round-unroll NCU report."""
import argparse
import json
from pathlib import Path

import ncu_report


def instances(action, name):
    metric = action.metric_by_name(name)
    ids = metric.correlation_ids()
    return {ids.as_string(i): metric.as_uint64(i) for i in range(metric.num_instances())}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    args = parser.parse_args()
    factor = json.loads((args.directory / 'build.json').read_text())['factor']
    reports = list(args.directory.glob('*.ncu-rep'))
    assert len(reports) == 1
    actions = ncu_report.load_report(str(reports[0])).range_by_idx(0)
    modes = ['direct', 'rotated', 'sass2', f'u{factor}_rotated', f'u{factor}_direct',
             'group16_direct', 'group16_rotated']
    assert actions.num_actions() == 2 * len(modes)
    kinds = ('long_scoreboard', 'short_scoreboard', 'wait', 'lg_throttle',
             'no_instruction', 'imc_miss', 'branch_resolving', 'dispatch_stall')
    rows = []
    for i in range(actions.num_actions()):
        action = actions.action_by_idx(i)
        mode, stride = modes[i % len(modes)], (0, 128)[i // len(modes)]
        ops = instances(action, 'sass__inst_executed_per_opcode_with_modifier_all')
        threads = instances(action, 'sass__thread_inst_executed_true_per_opcode_with_modifier_all')
        get = lambda name: action.metric_by_name(name).as_double()
        requests = get('l1tex__t_requests_pipe_lsu_mem_global_op_st.sum')
        sectors = get('l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum')
        assert ops['HMMA.16816.F32'] == 2048 and ops['MUFU.EX2'] == 4096 and ops['FADD'] == 4096
        assert sum(v for k, v in threads.items() if k.startswith('STG')) == 16 * 32768 + 33
        assert requests == 16 * 1024 + 2 and sectors == 16 * 16384 + 17
        stalls = {k: get('smsp__warps_issue_stalled_' + k + '.sum') / 1024 for k in kinds}
        pc_samples = {}
        for kind in ('long_scoreboard', 'short_scoreboard', 'wait'):
            metric = action.metric_by_name('smsp__pcsamp_warps_issue_stalled_' + kind)
            ids = metric.correlation_ids()
            samples = [(metric.as_uint64(j), ids.as_uint64(j)) for j in range(metric.num_instances())
                       if metric.as_uint64(j)]
            pc_samples[kind] = [{'samples': n, 'pc': hex(pc), 'sass': action.sass_by_pc(pc).strip()}
                                for n, pc in sorted(samples, reverse=True)[:10]]
        row = {'mode': mode, 'stride': stride, 'registers': int(get('launch__registers_per_thread')),
               'warp_instructions': sum(ops.values()), 'warp_opcodes': ops,
               'store_requests': requests, 'store_sectors': sectors,
               'stalls_per_round': stalls, 'pc_samples': pc_samples}
        rows.append(row)
        print(stride, mode, 'registers', row['registers'], 'warp_instructions', row['warp_instructions'],
              *(f'{k}={stalls[k]:.2f}' for k in kinds))
    (args.directory / 'analysis.json').write_text(json.dumps(rows, indent=2) + '\n')
    print('PASS: all 14 actions have equal MMA, exp, add and actual store counts')


if __name__ == '__main__':
    main()
