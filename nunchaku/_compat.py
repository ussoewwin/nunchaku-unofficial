"""Compatibility imports for diffusers and transformers APIs used by Nunchaku.

The core library imports a number of symbols from diffusers and transformers.
Every such import goes through this module so that the current dependency
locations are defined in one place.
"""

from __future__ import annotations

import importlib
from typing import Any

import diffusers
import transformers

__version__ = diffusers.__version__

__all__ = ["__version__", "diffusers", "transformers"]

_MISSING = object()


def _resolve(name: str, *module_paths: str) -> Any:
    """Return ``name`` from the first module in ``module_paths`` that provides it."""
    for module_path in module_paths:
        try:
            module = importlib.import_module(module_path)
        except ImportError:
            continue
        value = getattr(module, name, _MISSING)
        if value is not _MISSING:
            return value
    raise ImportError(
        f"Cannot import {name!r} from any of: {', '.join(module_paths)}. "
        "The installed diffusers/transformers version may be incompatible."
    )


_DIFFUSERS_SYMBOLS: dict[str, tuple[str, ...]] = {
    "DiffusionPipeline": ("diffusers",),
    "FluxTransformer2DModel": ("diffusers",),
    "SanaTransformer2DModel": ("diffusers",),
    "FluxPipeline": ("diffusers",),
    "register_to_config": ("diffusers.configuration_utils",),
    "PipelineImageInput": ("diffusers.image_processor",),
    "FluxLoraLoaderMixin": ("diffusers.loaders",),
    "GELU": ("diffusers.models.activations",),
    "BasicTransformerBlock": ("diffusers.models.attention",),
    "FeedForward": ("diffusers.models.attention",),
    "dispatch_attention_fn": ("diffusers.models.attention_dispatch",),
    "Attention": ("diffusers.models.attention_processor",),
    "Transformer2DModelOutput": ("diffusers.models.modeling_outputs",),
    "AdaLayerNormZero": ("diffusers.models.normalization",),
    "AdaLayerNormZeroSingle": ("diffusers.models.normalization",),
    "RMSNorm": ("diffusers.models.normalization",),
    "FluxAttention": ("diffusers.models.transformers.transformer_flux",),
    "FluxSingleTransformerBlock": ("diffusers.models.transformers.transformer_flux",),
    "FluxTransformerBlock": ("diffusers.models.transformers.transformer_flux",),
    "QwenEmbedRope": ("diffusers.models.transformers.transformer_qwenimage",),
    "QwenImageTransformer2DModel": ("diffusers.models.transformers.transformer_qwenimage",),
    "QwenImageTransformerBlock": ("diffusers.models.transformers.transformer_qwenimage",),
    "apply_rotary_emb_qwen": ("diffusers.models.transformers.transformer_qwenimage",),
    "ZImageTransformer2DModel": ("diffusers.models.transformers.transformer_z_image",),
    "ZImageTransformerBlock": ("diffusers.models.transformers.transformer_z_image",),
    "ZSingleStreamAttnProcessor": ("diffusers.models.transformers.transformer_z_image",),
    "CrossAttnDownBlock2D": ("diffusers.models.unets.unet_2d_blocks",),
    "CrossAttnUpBlock2D": ("diffusers.models.unets.unet_2d_blocks",),
    "DownBlock2D": ("diffusers.models.unets.unet_2d_blocks",),
    "Transformer2DModel": ("diffusers.models.unets.unet_2d_blocks",),
    "UNetMidBlock2DCrossAttn": ("diffusers.models.unets.unet_2d_blocks",),
    "UpBlock2D": ("diffusers.models.unets.unet_2d_blocks",),
    "UNet2DConditionModel": ("diffusers.models.unets.unet_2d_condition",),
    "calculate_shift": ("diffusers.pipelines.flux.pipeline_flux",),
    "retrieve_timesteps": ("diffusers.pipelines.flux.pipeline_flux",),
    "FluxPipelineOutput": ("diffusers.pipelines.flux.pipeline_output",),
    "logging": ("diffusers.utils",),
    "USE_PEFT_BACKEND": ("diffusers.utils.constants",),
    "is_torch_version": ("diffusers.utils.import_utils",),
    "scale_lora_layers": ("diffusers.utils.peft_utils",),
    "unscale_lora_layers": ("diffusers.utils.peft_utils",),
    "convert_unet_state_dict_to_peft": ("diffusers.utils.state_dict_utils",),
}

_TRANSFORMERS_SYMBOLS: dict[str, tuple[str, ...]] = {
    "AutoConfig": ("transformers",),
    "AutoModel": ("transformers",),
    "AutoModelForMaskedLM": ("transformers",),
    "AutoTokenizer": ("transformers",),
    "PretrainedConfig": ("transformers",),
    "AutoModelForCausalLM": ("transformers",),
    "T5Config": ("transformers",),
    "T5EncoderModel": ("transformers",),
}

for _symbol, _paths in _DIFFUSERS_SYMBOLS.items():
    globals()[_symbol] = _resolve(_symbol, *_paths)
for _symbol, _paths in _TRANSFORMERS_SYMBOLS.items():
    globals()[_symbol] = _resolve(_symbol, *_paths)
del _symbol, _paths

ZImageFeedForward = _resolve("FeedForward", "diffusers.models.transformers.transformer_z_image")

compute_text_seq_len_from_mask = _resolve(
    "compute_text_seq_len_from_mask",
    "diffusers.models.transformers.transformer_qwenimage",
)

apply_lora_scale = _resolve(
    "apply_lora_scale",
    "diffusers.utils.peft_utils",
)


def qwen_rope_embed(pos_embed_module, img_shapes, text_seq_lens, device):
    """Call ``QwenEmbedRope`` with the current diffusers signature."""
    max_len = text_seq_lens if isinstance(text_seq_lens, int) else max(text_seq_lens)
    return pos_embed_module(img_shapes, device=device, max_txt_seq_len=max_len)
