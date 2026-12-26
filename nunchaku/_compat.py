"""Compatibility imports for diffusers and transformers APIs used by Nunchaku.

The core library imports a number of public and internal symbols from diffusers
and transformers. Some of them live in private modules whose locations move
between upstream releases. Every such import goes through this module, and each
symbol is resolved from a list of candidate module paths (current location
first, then parent/legacy locations), so an upstream move only requires an
update here.
"""

from __future__ import annotations

import importlib
from typing import Any

import diffusers
import torch
import transformers

__version__ = diffusers.__version__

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
    "DiffusionPipeline": ("diffusers", "diffusers.pipelines.pipeline_utils", "diffusers.pipelines"),
    "FluxTransformer2DModel": (
        "diffusers",
        "diffusers.models.transformers.transformer_flux",
        "diffusers.models.transformers",
        "diffusers.models",
    ),
    "SanaTransformer2DModel": (
        "diffusers",
        "diffusers.models.transformers.sana_transformer",
        "diffusers.models.transformers",
        "diffusers.models",
    ),
    "FluxPipeline": ("diffusers", "diffusers.pipelines.flux.pipeline_flux", "diffusers.pipelines"),
    "register_to_config": ("diffusers.configuration_utils", "diffusers"),
    "PipelineImageInput": ("diffusers.image_processor", "diffusers.pipelines", "diffusers"),
    "FluxLoraLoaderMixin": ("diffusers.loaders", "diffusers.loaders.lora_pipeline", "diffusers"),
    "GELU": ("diffusers.models.activations", "diffusers.models", "diffusers"),
    "BasicTransformerBlock": ("diffusers.models.attention", "diffusers.models", "diffusers"),
    "FeedForward": ("diffusers.models.attention", "diffusers.models", "diffusers"),
    "dispatch_attention_fn": ("diffusers.models.attention_dispatch", "diffusers.models", "diffusers"),
    "Attention": ("diffusers.models.attention_processor", "diffusers.models", "diffusers"),
    "Transformer2DModelOutput": ("diffusers.models.modeling_outputs", "diffusers.models", "diffusers"),
    "AdaLayerNormZero": ("diffusers.models.normalization", "diffusers.models", "diffusers"),
    "AdaLayerNormZeroSingle": ("diffusers.models.normalization", "diffusers.models", "diffusers"),
    "RMSNorm": ("diffusers.models.normalization", "diffusers.models", "diffusers"),
    "FluxAttention": (
        "diffusers.models.transformers.transformer_flux",
        "diffusers.models.transformers",
        "diffusers.models",
        "diffusers",
    ),
    "FluxSingleTransformerBlock": (
        "diffusers.models.transformers.transformer_flux",
        "diffusers.models.transformers",
        "diffusers.models",
        "diffusers",
    ),
    "FluxTransformerBlock": (
        "diffusers.models.transformers.transformer_flux",
        "diffusers.models.transformers",
        "diffusers.models",
        "diffusers",
    ),
    "QwenEmbedRope": (
        "diffusers.models.transformers.transformer_qwenimage",
        "diffusers.models.transformers",
        "diffusers.models",
        "diffusers",
    ),
    "QwenImageTransformer2DModel": (
        "diffusers.models.transformers.transformer_qwenimage",
        "diffusers.models.transformers",
        "diffusers.models",
        "diffusers",
    ),
    "QwenImageTransformerBlock": (
        "diffusers.models.transformers.transformer_qwenimage",
        "diffusers.models.transformers",
        "diffusers.models",
        "diffusers",
    ),
    "apply_rotary_emb_qwen": (
        "diffusers.models.transformers.transformer_qwenimage",
        "diffusers.models.transformers",
        "diffusers.models",
        "diffusers",
    ),
    "ZImageTransformer2DModel": (
        "diffusers.models.transformers.transformer_z_image",
        "diffusers.models.transformers",
        "diffusers.models",
        "diffusers",
    ),
    "ZImageTransformerBlock": (
        "diffusers.models.transformers.transformer_z_image",
        "diffusers.models.transformers",
        "diffusers.models",
        "diffusers",
    ),
    "ZSingleStreamAttnProcessor": (
        "diffusers.models.transformers.transformer_z_image",
        "diffusers.models.transformers",
        "diffusers.models",
        "diffusers",
    ),
    "CrossAttnDownBlock2D": (
        "diffusers.models.unets.unet_2d_blocks",
        "diffusers.models.unets",
        "diffusers.models",
        "diffusers",
    ),
    "CrossAttnUpBlock2D": (
        "diffusers.models.unets.unet_2d_blocks",
        "diffusers.models.unets",
        "diffusers.models",
        "diffusers",
    ),
    "DownBlock2D": ("diffusers.models.unets.unet_2d_blocks", "diffusers.models.unets", "diffusers.models", "diffusers"),
    "Transformer2DModel": (
        "diffusers.models.unets.unet_2d_blocks",
        "diffusers.models.transformers.transformer_2d",
        "diffusers.models.transformers",
        "diffusers.models",
        "diffusers",
    ),
    "UNetMidBlock2DCrossAttn": (
        "diffusers.models.unets.unet_2d_blocks",
        "diffusers.models.unets",
        "diffusers.models",
        "diffusers",
    ),
    "UpBlock2D": ("diffusers.models.unets.unet_2d_blocks", "diffusers.models.unets", "diffusers.models", "diffusers"),
    "UNet2DConditionModel": (
        "diffusers.models.unets.unet_2d_condition",
        "diffusers.models.unets",
        "diffusers.models",
        "diffusers",
    ),
    "calculate_shift": (
        "diffusers.pipelines.flux.pipeline_flux",
        "diffusers.pipelines.flux",
        "diffusers.pipelines",
        "diffusers",
    ),
    "retrieve_timesteps": (
        "diffusers.pipelines.flux.pipeline_flux",
        "diffusers.pipelines.flux",
        "diffusers.pipelines",
        "diffusers",
    ),
    "FluxPipelineOutput": (
        "diffusers.pipelines.flux.pipeline_output",
        "diffusers.pipelines.flux",
        "diffusers.pipelines",
        "diffusers",
    ),
    "logging": ("diffusers.utils", "diffusers"),
    "USE_PEFT_BACKEND": ("diffusers.utils.constants", "diffusers.utils", "diffusers"),
    "is_torch_version": ("diffusers.utils.import_utils", "diffusers.utils", "diffusers"),
    "scale_lora_layers": ("diffusers.utils.peft_utils", "diffusers.utils", "diffusers"),
    "unscale_lora_layers": ("diffusers.utils.peft_utils", "diffusers.utils", "diffusers"),
    "convert_unet_state_dict_to_peft": ("diffusers.utils.state_dict_utils", "diffusers.utils", "diffusers"),
}

_TRANSFORMERS_SYMBOLS: dict[str, tuple[str, ...]] = {
    "AutoConfig": ("transformers", "transformers.models.auto.configuration_auto"),
    "AutoModel": ("transformers", "transformers.models.auto.modeling_auto"),
    "AutoModelForMaskedLM": ("transformers", "transformers.models.auto.modeling_auto"),
    "AutoTokenizer": ("transformers", "transformers.models.auto.tokenization_auto"),
    "PretrainedConfig": ("transformers", "transformers.configuration_utils"),
    "AutoModelForCausalLM": ("transformers", "transformers.models.auto.modeling_auto"),
    "T5Config": ("transformers", "transformers.models.t5.configuration_t5"),
    "T5EncoderModel": ("transformers", "transformers.models.t5.modeling_t5"),
}

for _symbol, _paths in _DIFFUSERS_SYMBOLS.items():
    globals()[_symbol] = _resolve(_symbol, *_paths)
for _symbol, _paths in _TRANSFORMERS_SYMBOLS.items():
    globals()[_symbol] = _resolve(_symbol, *_paths)
del _symbol, _paths

ZImageFeedForward = _resolve(
    "FeedForward",
    "diffusers.models.transformers.transformer_z_image",
    "diffusers.models.transformers",
    "diffusers.models",
    "diffusers",
)

try:
    compute_text_seq_len_from_mask = _resolve(
        "compute_text_seq_len_from_mask",
        "diffusers.models.transformers.transformer_qwenimage",
        "diffusers.models.transformers",
        "diffusers.models",
        "diffusers",
    )
except ImportError:

    def compute_text_seq_len_from_mask(encoder_hidden_states, encoder_hidden_states_mask):
        """Fallback for diffusers versions without the helper (returns (seq_len, per_sample_len, mask))."""
        text_seq_len = encoder_hidden_states.shape[1]
        if encoder_hidden_states_mask is None:
            return text_seq_len, None, None
        if encoder_hidden_states_mask.dtype != torch.bool:
            encoder_hidden_states_mask = encoder_hidden_states_mask.to(torch.bool)
        position_ids = torch.arange(text_seq_len, device=encoder_hidden_states.device, dtype=torch.long)
        active_positions = torch.where(encoder_hidden_states_mask, position_ids, position_ids.new_zeros(()))
        has_active = encoder_hidden_states_mask.any(dim=1)
        per_sample_len = torch.where(
            has_active,
            active_positions.max(dim=1).values + 1,
            torch.as_tensor(text_seq_len, device=encoder_hidden_states.device),
        )
        return text_seq_len, per_sample_len, encoder_hidden_states_mask

try:
    apply_lora_scale = _resolve(
        "apply_lora_scale",
        "diffusers.utils.peft_utils",
        "diffusers.utils",
        "diffusers",
    )
except ImportError:
    import functools

    def apply_lora_scale(kwargs_name="joint_attention_kwargs"):
        """Fallback LoRA-scale decorator compatible with older diffusers releases."""

        def decorator(forward_fn):
            @functools.wraps(forward_fn)
            def wrapper(self, *args, **kwargs):
                from diffusers.utils.peft_utils import scale_lora_layers, unscale_lora_layers

                lora_scale = 1.0
                attention_kwargs = kwargs.get(kwargs_name)
                if attention_kwargs is not None:
                    attention_kwargs = dict(attention_kwargs)
                    kwargs[kwargs_name] = attention_kwargs
                    lora_scale = attention_kwargs.pop("scale", 1.0)
                try:
                    if lora_scale != 1.0:
                        scale_lora_layers(self, lora_scale)
                    return forward_fn(self, *args, **kwargs)
                finally:
                    if lora_scale != 1.0:
                        unscale_lora_layers(self, lora_scale)

            return wrapper

        return decorator

def qwen_rope_embed(pos_embed_module, img_shapes, text_seq_lens, device):
    """Call ``QwenEmbedRope`` in a way compatible with both diffusers 0.36 and 0.43."""
    import inspect

    params = inspect.signature(pos_embed_module.forward).parameters
    if "max_txt_seq_len" in params:
        max_len = text_seq_lens if isinstance(text_seq_lens, int) else max(text_seq_lens)
        return pos_embed_module(img_shapes, device=device, max_txt_seq_len=max_len)
    seq_lens = text_seq_lens if isinstance(text_seq_lens, list) else [text_seq_lens]
    return pos_embed_module(img_shapes, seq_lens, device=device)
