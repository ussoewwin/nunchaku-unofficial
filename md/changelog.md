# Changelog

## [1.3.1.post2] - 2026-12-29

**Bumped version to 1.3.1.post2** and fixed tensor-interop, `cast` bounds, rotary-embedding error handling and `wtscale` persistence bugs identified from upstream issue review.

- Fixed `cast_kernel` out-of-bounds reads and writes for element counts that are not a multiple of the block size by adding bounds guards and a scalar tail path ([nunchux-ai/nunchaku#963](https://github.com/nunchux-ai/nunchaku/issues/963)).
- Fixed non-contiguous tensor handling in torch interop: `from_torch` materializes non-contiguous inputs via `.contiguous()`, and `to_torch` converts non-contiguous internal tensors through a strided `from_blob` view and copy instead of aborting on `assert`, locking the non-contiguous source buffer with `Tensor::lockBuffer` ([nunchux-ai/nunchaku#938](https://github.com/nunchux-ai/nunchaku/issues/938)).
- Changed `gemm_w4a4` `rotary_emb` validation to raise a Python `RuntimeError` containing the received and expected shapes instead of a C++ `assert` that aborted the process ([nunchux-ai/nunchaku#932](https://github.com/nunchux-ai/nunchaku/issues/932)).
- Fixed `wtscale` persistence for NVFP4 `SVDQW4A4Linear`: non-default `wtscale` values are saved and loaded as BF16 shape `[1]` via `_save_to_state_dict` and `_load_from_state_dict`, and `patch_scale_key` reads `wtscale` non-destructively while tolerating missing `wtscale` keys ([nunchux-ai/nunchaku#862](https://github.com/nunchux-ai/nunchaku/issues/862)).
- Fixed plugin compatibility with the ComfyUI-nunchaku `NunchakuQwenImage` loader by omitting default `wtscale` (`1.0`) values from `state_dict()` so strict checkpoint key validation passes for checkpoints that omit `wtscale` on some layers, while still preserving non-default values.
- Fixed `check_hardware_compatibility` to accept `sm_90` (Hopper) for INT4 quantization while leaving `sm_100` unchanged ([nunchux-ai/nunchaku#950](https://github.com/nunchux-ai/nunchaku/issues/950)).

Release notes: [v1.3.1.post2](https://github.com/ussoewwin/nunchaku-unofficial/releases/tag/v1.3.1.post2)

## [1.3.1.post1] - 2026-12-27

**Bumped version to 1.3.1.post1** and dropped legacy dependency shims for the latest dependency stack (Python 3.13+ / latest PyTorch / CUDA 13.5 / diffusers 0.43).

- Removed legacy `hf_hub_download` kwargs (`proxies`, `resume_download`, `force_filename`, `local_dir_use_symlinks`) that are no longer accepted by `huggingface-hub` 2.x.
- Simplified `nunchaku/_compat.py` to current single module paths and removed old fallbacks (`compute_text_seq_len_from_mask`, `apply_lora_scale`) and diffusers `<0.31` version gates.
- Aligned ZImage and QwenImage forward signatures with the current diffusers (0.43) signature; removed legacy `txt_seq_lens` parameter and 0.36 positional tail support.
- Updated packaging metadata (`requires-python >=3.13`, `torch>=2.16`, latest dependency floors and CI pins), GitHub workflows, build scripts, and pre-commit hook revisions to the current versions.
- Removed dead Docker build scripts (`scripts/build_docker.sh`, `scripts/build_docker_torch27.sh`, `scripts/build_docker_torch28.sh`) whose referenced `docker/` directory does not exist.

Release notes: [v1.3.1.post1](https://github.com/ussoewwin/nunchaku-unofficial/releases/tag/v1.3.1.post1)

## [1.3.1] - 2026-12-26

**Implemented the core library update plan** (`md/CORE_PYLIB_UPDATE_PLAN_2026-12-13.md`) and set the package version to 1.3.1, restoring backward compatibility with diffusers 0.36 while supporting diffusers 0.43.0.

- Fixed confirmed core-library bugs: `from_linear` dtype/device fallbacks when `weight=None`, name-matched copying in `copy_params_into`, `weights_only=True` in the factory loader, and the EVA-CLIP attention backend (xformers → SDPA).
- Added `nunchaku/_compat.py`, a compatibility layer that unifies imports of diffusers (0.36–0.43) and transformers symbols across the package.
- Restored backward-compatible forward signatures for Z-Image and QwenImage (diffusers 0.36 positional order) while supporting the diffusers 0.43.0 signatures (`attention_kwargs` LoRA scaling, `modulate_index`, `additional_t_cond`, `zero_cond_t`).
- Added LoRA delta hooks on `AWQW4A16Linear` (`add_lora_delta` / `clear_lora_deltas`).
- Added documentation (README fork notes, Windows wheel build guide, core library update acceptance report) and 24 unit tests.

Release notes: [v1.3.1](https://github.com/ussoewwin/nunchaku-unofficial/releases/tag/v1.3.1)
