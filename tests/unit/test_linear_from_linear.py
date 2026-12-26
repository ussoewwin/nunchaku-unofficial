import unittest

import torch
from torch import nn

from nunchaku.models.linear import SVDQW4A4Linear


class TestSVDQW4A4LinearFromLinear(unittest.TestCase):
    def test_normal_linear_with_device_kwarg(self):
        linear = nn.Linear(64, 128, bias=False)
        out = SVDQW4A4Linear.from_linear(linear, torch_dtype=torch.bfloat16, device="cpu")
        self.assertIsInstance(out, SVDQW4A4Linear)
        self.assertEqual((out.in_features, out.out_features), (64, 128))
        self.assertIsNone(out.bias)
        self.assertIs(out.torch_dtype, torch.bfloat16)
        self.assertEqual(out.qweight.device.type, "cpu")

    def test_normal_linear_defaults_from_weight(self):
        linear = nn.Linear(64, 128, bias=True).to(torch.float32)
        out = SVDQW4A4Linear.from_linear(linear)
        self.assertIs(out.torch_dtype, torch.float32)
        self.assertEqual(out.bias.device.type, "cpu")

    def test_weight_none_with_torch_dtype(self):
        linear = nn.Linear(64, 128, bias=False)
        linear.weight = None
        out = SVDQW4A4Linear.from_linear(linear, torch_dtype=torch.bfloat16, device="cpu")
        self.assertIsInstance(out, SVDQW4A4Linear)
        self.assertIs(out.torch_dtype, torch.bfloat16)

    def test_weight_none_requires_torch_dtype(self):
        linear = nn.Linear(64, 128, bias=False)
        linear.weight = None
        with self.assertRaisesRegex(TypeError, "linear.weight is None"):
            SVDQW4A4Linear.from_linear(linear, device="cpu")


if __name__ == "__main__":
    unittest.main()
