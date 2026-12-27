# Changelog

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
