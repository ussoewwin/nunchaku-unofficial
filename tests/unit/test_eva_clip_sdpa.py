import unittest

import torch

from nunchaku.models.pulid.eva_clip import eva_vit_model, model, transformer


class TestEvaClipSdpa(unittest.TestCase):
    def test_xops_imports_removed(self):
        self.assertFalse(hasattr(eva_vit_model, "XFORMERS_IS_AVAILBLE"))
        self.assertFalse(hasattr(transformer, "xops"))
        self.assertFalse(hasattr(model, "xops"))

    def test_eva_attention_xattn_matches_manual(self):
        torch.manual_seed(0)
        attn = eva_vit_model.Attention(dim=32, num_heads=4, xattn=True, subln=True).eval()
        x = torch.randn(2, 10, 32)
        with torch.no_grad():
            attn.xattn = True
            y_sdpa = attn(x)
            attn.xattn = False
            y_manual = attn(x)
        self.assertTrue(torch.allclose(y_sdpa, y_manual, atol=1e-5, rtol=1e-4))

    def test_eva_vit_honors_xattn_and_matches_manual(self):
        torch.manual_seed(0)
        kwargs = dict(
            img_size=28,
            patch_size=14,
            embed_dim=32,
            depth=2,
            num_heads=4,
            mlp_ratio=2.0,
            use_mean_pooling=False,
        )
        vit = eva_vit_model.EVAVisionTransformer(xattn=True, **kwargs).eval()
        self.assertTrue(vit.blocks[0].attn.xattn)
        x = torch.randn(1, 3, 28, 28)
        with torch.no_grad():
            y_sdpa = vit(x)
            for block in vit.blocks:
                block.attn.xattn = False
            y_manual = vit(x)
        self.assertTrue(torch.allclose(y_sdpa, y_manual, atol=1e-5, rtol=1e-4))

    def test_clip_text_attention_xattn_matches_manual(self):
        torch.manual_seed(0)
        attn = transformer.Attention(dim=32, num_heads=4, xattn=True).eval()
        x = torch.randn(10, 3, 32)
        mask = torch.empty(10, 10)
        mask.fill_(float("-inf"))
        mask.triu_(1)
        for attn_mask in (mask, None):
            with torch.no_grad():
                attn.xattn = True
                y_sdpa = attn(x, attn_mask=attn_mask)
                attn.xattn = False
                y_manual = attn(x, attn_mask=attn_mask)
            self.assertTrue(torch.allclose(y_sdpa, y_manual, atol=1e-5, rtol=1e-4))


if __name__ == "__main__":
    unittest.main()
