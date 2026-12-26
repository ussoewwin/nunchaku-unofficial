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
