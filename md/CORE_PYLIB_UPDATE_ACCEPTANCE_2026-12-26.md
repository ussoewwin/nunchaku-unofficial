# Nunchaku Core Python Library Update: Baseline and Acceptance Record (2026-12-26)

This record documents the P0 baseline measured on fork main `2bd7990` before the changes and the acceptance measurements after implementing `md/CORE_PYLIB_UPDATE_PLAN_2026-12-13.md`.

- **Validation Host**: Python 3.14.11, torch 2.15.0+cu134, diffusers 0.43.0, transformers 5.27.1; xformers not installed; pytest not installed
- **Baseline Revision**: `2bd7990` (working tree clean before edits)
- **After Implementation**: working tree changes for P1/P2/P5 plus version `1.3.1`

## 1. Baseline (before changes)

- **Import probe**: 29/29 core modules imported from the repository source (measured 2026-12-21 on diffusers 0.43.0 / transformers 5.27.1).
- **SVDQW4A4Linear.from_linear defects** (measured 2026-12-26):
  - `nn.Linear` + `torch_dtype=...` + `device=...`: `TypeError: ... got multiple values for keyword argument 'device'` at `nunchaku/models/linear.py:153`.
  - `linear.weight = None` + `torch_dtype=...`: `AttributeError: 'NoneType' object has no attribute 'dtype'` at `nunchaku/models/linear.py:152`.
  - `linear.weight = None` without `torch_dtype`: the same `AttributeError`.
  - `nn.Linear` + `torch_dtype` only (no `device` keyword): accepted.
- **EVA-CLIP xformers state**: `eva_vit_model.XFORMERS_IS_AVAILBLE = False`, `transformer.xops = None`, `model.xops = None`; xformers is not installed.
- **EVA02 checkpoint load**: `EVA02_CLIP_L_336_psz14_s6B.pt` loads with the torch 2.15 default `weights_only=True` (712 entries).
- **copy_params_into CPU-offload measurement**: local QwenImage FP4 checkpoint (`nunchaku_qwen_image_2512_best_quality_fp4.safetensors`), 60 transformer blocks; `NunchakuQwenImageTransformer2DModel.from_pretrained(..., device="cpu")`, `set_offload(True, use_pin_memory=False)`, then `CPUOffloadManager.load_block(i)` for blocks 1-59: copied 59/59, 0 parameter/buffer/wtscale mismatches, `step()` x3 OK, GPU max 0.76 GB. The `copy_params_into` trigger was not reproduced, so no change was made to it (per plan item 3).
- **Existing test suite**: not run; pytest is not installed in the validation Python and the existing GPU tests need model downloads.

## 2. After implementation (measured 2026-12-26)

- **Unit tests**: `python -B -m unittest discover -s tests/unit -t .` — 16 tests, OK (1.038 s).
  - `tests/unit/test_linear_from_linear.py`: 4 tests
  - `tests/unit/test_copy_params_into.py`: 1 test
  - `tests/unit/test_eva_clip_sdpa.py`: 4 tests
  - `tests/unit/test_eva_clip_torch_load.py`: 2 tests
  - `tests/unit/test_compat_imports.py`: 5 tests
- **Import probe**: 29/29 modules imported from the repository source through `nunchaku/_compat.py` (9.4 s).
- **P2 structure**: direct diffusers/transformers imports outside `nunchaku/_compat.py`: 0 (AST check in unit test); symbols resolved: 42 diffusers + 8 transformers + `ZImageFeedForward` alias.
- **`SVDQW4A4Linear.from_linear` after fix**:
  - normal Linear + `torch_dtype` + `device` kwargs: OK (`SVDQW4A4Linear`, bfloat16, CPU).
  - `weight = None` + `torch_dtype` + `device`: OK.
  - `weight = None` without `torch_dtype`: raises `TypeError: ... linear.weight is None; pass torch_dtype= ...`.
- **EVA-CLIP SDPA**:
  - `EVAVisionTransformer` accepts `xattn=True` with no xformers installed.
  - EVA02 real weights (local EVA02 checkpoint, CUDA, fp32, eval): SDPA `xattn=True` vs manual `xattn=False` output — shape `(1, 768)`, `max_abs_diff = 2.1606683731079102e-07`, cosine `1.0`, `allclose(atol=1e-4, rtol=1e-3) = True`.
  - Unit tests compare both `eva_vit_model.Attention` and `transformer.Attention` (masked/unmasked) with the manual branch; all pass.
- **`torch.load`**: `factory.load_state_dict` passes `weights_only=True` (unit test) and reads a saved checkpoint.
- **Version**: `nunchaku/__version__.py` = `1.3.1`.
- **Not run**: end-to-end generation smoke and the existing GPU/model tests (pytest not installed; require model downloads and an HF token). `pre-commit`/`isort`/`black`/`ruff`/`mdformat` are not installed on the validation host; `git diff --check` passed.

## 3. Commands

Unit tests:

```shell
python -B -m unittest discover -s tests/unit -t .
```

Import probe: imported the 29-module list defined in `tests/unit/test_compat_imports.py` with the repository root on `sys.path`.
## 4. v1.3.1 final verification: diffusers 0.36.0 (backward compat) and diffusers 0.43.0 (latest)

Target range: `pyproject.toml` keeps `diffusers>=0.36`. Both 0.36.0 and 0.43.0 were tested.

### Unit tests

- `python -B -m unittest discover -s tests/unit -t .` -> 24 tests, OK.

### diffusers 0.36.0 (wheel extracted in a temporary directory outside the repo, deleted afterwards)

- Import probe: 29/29 core modules OK.
- `qwen_rope_embed` with the real 0.36 `QwenEmbedRope(theta=10000, axes_dim=[16,56,56], scale_rope=True)` returned valid frequency tensors.
- Z-Image GPU forward with 0.36 positional order `(x, t, cap, 2, 1, False)` on `svdq-fp4_r128-z-image-turbo.safetensors`: output `(16, 1, 64, 64)`, finite True (21.5 s).
- QwenImage forward with legacy positional order `(hidden, enc, None, t, [[(1,16,16)]], [16], None, None, None, False)` on `nunchaku_qwen_image_2512_best_quality_fp4.safetensors` (offload): output `(1, 256, 64)`, finite True (14.6 s).

### diffusers 0.43.0 (host environment)

- Import probe: 29/29 core modules OK.
- Z-Image forward on `svdq-fp4_r128-z-image-turbo.safetensors` with `joint_attention_kwargs={'scale': 0.5}, return_dict=False` and with positional `return_dict=False`: output `(16, 1, 64, 64)`, finite True.
- QwenImage forward with pipeline-style keyword arguments (`hidden_states`, `timestep`, `guidance`, `encoder_hidden_states_mask`, `encoder_hidden_states`, `img_shapes`, `attention_kwargs`, `return_dict=False`): output `(1, 256, 64)`, finite True.
- FLUX forward on `svdq-fp4_r32-flux.1-dev.safetensors`: output `(1, 16, 64)`, finite True.

### LoRA delta hook on `AWQW4A16Linear`

- Unit test with mocked GEMV: `add_lora_delta` / `clear_lora_deltas` match `scale * (x @ A^T @ B^T)`.
- Real GPU AWQ linear (QwenImage `img_mod[1]`): output delta matches formula with cosine 0.9999973 (relative max error 0.005 from bfloat16 rounding); `clear_lora_deltas` restores exact base output.
