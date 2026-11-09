"""CPU checks for the G64/U64 weight and block-scale permutation."""
import unittest

import torch

from bench_cutlass_paired import Paired


class PairedPackingTest(unittest.TestCase):
    def test_weight_and_scale_groups(self):
        n, k = 384, 512
        gate = torch.arange(n * k, dtype=torch.int32).reshape(n, k)
        up = gate + n * k
        gs = torch.arange((n // 128) * (k // 128), dtype=torch.float32).reshape(n // 128, k // 128)
        us = gs + 1000
        w, sw = Paired.pack((None, gate, up, None, gs, us))
        self.assertEqual(tuple(w.shape), (2 * n, k))
        self.assertEqual(tuple(sw.shape), (2 * n // 64, k // 128))
        for block in range(n // 64):
            self.assertTrue(torch.equal(w[128*block:128*block+64], gate[64*block:64*block+64]))
            self.assertTrue(torch.equal(w[128*block+64:128*block+128], up[64*block:64*block+64]))
            self.assertTrue(torch.equal(sw[2*block], gs[block//2]))
            self.assertTrue(torch.equal(sw[2*block+1], us[block//2]))


if __name__ == '__main__':
    unittest.main()
