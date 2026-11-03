"""Regression checks for misleading source/PTX correlation; no CUDA execution."""
import unittest

from sass_correlation import line_records, ptx_source_locations, wgmma_candidates


class LineRangeTests(unittest.TestCase):
    def test_scheduled_wgmma_does_not_acquire_its_own_load_line_record(self):
        records = line_records('''
//## File ".nv_debug_ptx_txt", line 80760
/*14b0*/ LDS R8, [R3+0x18020];
/*14c0*/ QGMMA.64x128x32.F32.E4M3.E4M3 R24, gdesc[UR20], R24;
/*14d0*/ R2UR UR20, R6;
//## File ".nv_debug_ptx_txt", line 80733
/*14e0*/ UMOV UR22, UR16;
''')
        self.assertEqual(records[0x14b0]['kind'], 'line')
        self.assertEqual(records[0x14c0], dict(
            locations=[['.nv_debug_ptx_txt', 80760]], anchor_pc=0x14b0, kind='range'))
        self.assertEqual(records[0x14e0]['anchor_pc'], 0x14e0)

    def test_zero_line_clears_a_previous_mapping(self):
        records = line_records('''
//## File "kernel.cu", line 4
/*0000*/ MOV R0, 1;
//## File "kernel.cu", line 0
/*0010*/ NOP;
/*0020*/ EXIT;
''')
        self.assertEqual(records[0x10]['locations'], [])
        self.assertEqual(records[0x20]['kind'], 'none')

    def test_a_new_text_section_cannot_inherit_another_functions_line(self):
        records = line_records('''
//## File "first.cu", line 7
/*0100*/ EXIT;
.section .text.second,"ax",@progbits
/*0000*/ MOV R0, 1;
''')
        self.assertEqual(records[0]['kind'], 'none')

    def test_inline_chain_is_kept_with_its_range_origin(self):
        records = line_records('''
//## File "mma.hpp", line 8 inlined at "kernel.cu", line 20
//## File "kernel.cu", line 20
/*0100*/ MOV R0, 1;
/*0110*/ NOP;
''')
        self.assertEqual(records[0x110]['locations'], [['mma.hpp', 8], ['kernel.cu', 20]])
        self.assertEqual(records[0x110]['anchor_pc'], 0x100)


class PtxInlineTests(unittest.TestCase):
    def test_repeated_leaf_loc_retains_the_current_outer_callsite(self):
        lines = '''.loc 1 214 11
.loc 2 88 3, function_name F, inlined_at 1 214 11
.loc 3 42 14, function_name G, inlined_at 2 88 3
wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 ...;
.loc 3 42 14, function_name G, inlined_at 2 88 3
wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 ...;
.loc 1 262 11
.loc 2 88 3, function_name F, inlined_at 1 262 11
.loc 3 42 14, function_name G, inlined_at 2 88 3
wgmma.mma_async.sync.aligned.m64n128k32.f32.e4m3.e4m3 ...;'''.splitlines()
        locations = list(ptx_source_locations(lines, {1: 'kernel.cu', 2: 'gemm.hpp', 3: 'mma.hpp'}))
        self.assertEqual(locations[3], [['mma.hpp', 42], ['gemm.hpp', 88], ['kernel.cu', 214]])
        self.assertEqual(locations[5], locations[3])
        self.assertEqual(locations[9][-1], ['kernel.cu', 262])

    def test_zero_loc_does_not_inherit_a_previous_non_inlined_source(self):
        locations = list(ptx_source_locations(['.loc 1 9 1', 'mov.u32 %r0, 1;', '.loc 1 0 1', 'ret;'], {1: 'kernel.cu'}))
        self.assertEqual(locations[-1], [])

    def test_candidate_group_is_not_a_guessed_one_to_one_pairing(self):
        mma = dict(op='QGMMA.64x128x32.F32.E4M3.E4M3', ptx_line=170)
        block = dict(code=[dict(op='MOV', ptx_line=100), mma])
        rows = [dict(number=n, text=f'wgmma.mma_async.sync.aligned.m64n{width}k32.f32.e4m3.e4m3 ...;')
                for n, width in [(90, 128), (110, 128), (130, 128), (140, 256), (160, 128), (180, 128)]]
        wgmma_candidates(block, rows)
        self.assertEqual(mma['ptx_candidates'], [110, 130, 160])
        self.assertEqual(mma['ptx_line'], 170)  # Original evidence stays intact.


if __name__ == '__main__':
    unittest.main()
