import unittest

import torch
from torch import nn

from nunchaku.utils import copy_params_into


class _TinyBlock(nn.Module):
    def __init__(self, wtscale):
        super().__init__()
        self.fc = nn.Linear(4, 4)
        self.wtscale = wtscale


class TestCopyParamsInto(unittest.TestCase):
    def test_same_layout_copies_values_and_wtscale(self):
        src = _TinyBlock(2.5)
        dst = _TinyBlock(1.0)
        with torch.no_grad():
            src.fc.weight.fill_(3.0)
            src.fc.bias.fill_(4.0)
        copy_params_into(src, dst, non_blocking=False)
        self.assertTrue(torch.equal(dst.fc.weight, src.fc.weight))
        self.assertTrue(torch.equal(dst.fc.bias, src.fc.bias))
        self.assertEqual(dst.wtscale, 2.5)


if __name__ == "__main__":
    unittest.main()
