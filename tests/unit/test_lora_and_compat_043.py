import unittest
from unittest import mock

import torch
from torch import nn

import nunchaku._compat as compat
from nunchaku.models import linear as linear_mod
from nunchaku.models.linear import AWQW4A16Linear
from nunchaku.models.transformers.transformer_qwenimage import NunchakuQwenImageTransformer2DModel


class TestAWQLoRADeltas(unittest.TestCase):
    def test_add_and_clear_lora_delta(self):
        torch.manual_seed(0)
        layer = AWQW4A16Linear(8, 12, bias=False, torch_dtype=torch.float32, device="cpu")
        x = torch.randn(2, 8)
        base = torch.zeros(2, 12)
        a = torch.randn(2, 8)
        b = torch.randn(12, 2)
        with mock.patch.object(linear_mod, "awq_gemv_w4a16_cuda", return_value=base.clone()):
            y0 = layer(x)
            layer.add_lora_delta(a, b, scale=2.0)
            y1 = layer(x)
            layer.clear_lora_deltas()
            y2 = layer(x)
        expected = (x @ a.t() @ b.t()) * 2.0
        self.assertTrue(torch.allclose(y1 - y0, expected, atol=1e-5))
        self.assertTrue(torch.equal(y2, y0))


class TestQwenForwardCompatibility(unittest.TestCase):
    def test_positional_order_preserved(self):
        params = list(__import__("inspect").signature(NunchakuQwenImageTransformer2DModel.forward).parameters)
        self.assertEqual(
            params[:11],
            [
                "self",
                "hidden_states",
                "encoder_hidden_states",
                "encoder_hidden_states_mask",
                "timestep",
                "img_shapes",
                "txt_seq_lens",
                "guidance",
                "attention_kwargs",
                "controlnet_block_samples",
                "return_dict",
            ],
        )
        self.assertEqual(params[11], "additional_t_cond")

    def test_qwen_rope_embed_calls_modern_and_legacy(self):
        class ModernRope(nn.Module):
            def forward(self, video_fhw, device=None, max_txt_seq_len=None):
                return ("modern", max_txt_seq_len)

        class LegacyRope(nn.Module):
            def forward(self, video_fhw, txt_seq_lens, device):
                return ("legacy", txt_seq_lens)

        self.assertEqual(compat.qwen_rope_embed(ModernRope(), [(1, 2, 2)], 16, torch.device("cpu")), ("modern", 16))
        self.assertEqual(compat.qwen_rope_embed(LegacyRope(), [(1, 2, 2)], 16, torch.device("cpu")), ("legacy", [16]))

    def test_apply_lora_scale_pops_scale_and_calls_scale_unscale(self):
        seen = []

        class Dummy(nn.Module):
            @compat.apply_lora_scale("joint_attention_kwargs")
            def forward(self, x, joint_attention_kwargs=None):
                seen.append(("fwd", (joint_attention_kwargs or {}).get("scale")))
                return x

        with mock.patch("diffusers.utils.peft_utils.scale_lora_layers") as ms, mock.patch(
            "diffusers.utils.peft_utils.unscale_lora_layers"
        ) as mu:
            Dummy()(torch.ones(1), joint_attention_kwargs={"scale": 0.5})
        self.assertEqual(seen, [("fwd", None)])
        self.assertEqual(ms.call_count, mu.call_count)


if __name__ == "__main__":
    unittest.main()
