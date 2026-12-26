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


class _NamedBlock(nn.Module):
    def __init__(self, bias, wtscale):
        super().__init__()
        self.a = nn.Linear(4, 4, bias=bias)
        self.wtscale = wtscale


class TestCopyParamsIntoRobust(unittest.TestCase):
    def test_name_matched_copy_and_wtscale_reset(self):
        src = nn.Module()
        src.a = _TinyBlock(2.0)
        dst = nn.Module()
        dst.a = _TinyBlock(1.0)
        with torch.no_grad():
            src.a.fc.weight.fill_(7.0)
        copy_params_into(src, dst, non_blocking=False)
        self.assertTrue(torch.equal(dst.a.fc.weight, src.a.fc.weight))
        self.assertEqual(dst.a.wtscale, 2.0)

    def test_wtscale_reset_when_src_has_none(self):
        src = nn.Module()
        src.a = nn.Linear(4, 4, bias=False)
        dst = nn.Module()
        dst.a = _TinyBlock(1.0)
        copy_params_into(src, dst, non_blocking=False)
        self.assertIsNone(dst.a.wtscale)

    def test_dst_without_wtscale_source_with_wtscale_does_not_raise(self):
        src = nn.Module()
        src.sub = _TinyBlock(3.0)
        dst = nn.Module()
        dst.sub = nn.Linear(4, 4)
        copy_params_into(src, dst, non_blocking=False)


if __name__ == "__main__":
    unittest.main()
