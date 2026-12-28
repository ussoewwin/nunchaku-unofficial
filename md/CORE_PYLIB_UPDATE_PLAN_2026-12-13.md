# Nunchaku Core Python Library Update Plan (fork ussoewwin/nunchaku-unofficial, main `0e9be47`)

Update plan for the Nunchaku core library as a Python library (ComfyUI-Nunchaku plugin is out of scope). Every statement below is tied to a measurement on the actual code and runtime. Statements that were not measured are marked as such.

- **Plan Date**: 2026-12-13 (revision 1), 2026-12-21 (revisions 2 and 3), 2026-12-26 (revision 4: executed state for v1.3.1), 2026-12-28 (revision 5: v1.3.1.post1 state — latest-only dependency stack; legacy shims and diffusers 0.36 backward compatibility removed)
- **Target Repository**: `ussoewwin/nunchaku-unofficial` (fork of `nunchux-ai/nunchaku`); v1.3.1 implementation history: `0e31e86` (initial P1/P2/P5 + version 1.3.1), `88a8131` (diffusers 0.43.0 forward signatures); v1.3.1.post1 implementation history: `f649d7c` (drop legacy dependency shims and update supported stack to Python 3.13+ / torch 2.16 / CUDA 13.5), `bf95096` (review findings), `4741648` (version bump + changelog), `d110827`, `adbef51`, `c6c4f7d`, `0e9be47` (docs)
- **Scope**: Python side of the core library. The ComfyUI-nunchaku plugin is excluded from this plan.
- **Hard Constraint**: the API surface imported by the plugin and by ComfyUI-QwenImageLoraLoader (QL) stays signature-stable, additive changes only
- **Value Center**: resolve at the core what downstream monkey patches currently work around, where the root cause is in the core
- **Execution Mode**: every change is gated by measured acceptance logs; push, tag, release and deployment to a live ComfyUI happen only on explicit instruction

---

## 1. Scope and Non-Goals

1. Target is the Python side of the core (`nunchaku/**/*.py`).
2. Out of scope, compiled-extension features: `flexible_block_num` (upstream branch `bbadd8b`, 2025-06-02, not merged upstream, 206 commits behind main). It touches 5 files: `nunchaku/csrc/flux.h`, `nunchaku/csrc/pybind.cpp`, `nunchaku/models/transformers/transformer_flux.py` and `src/FluxModel.{cpp,h}`; it changes the compiled extension and its Python wrapper.
3. Out of scope, plugin-side items (ComfyUI-nunchaku `models/zimage.py` and others):
   - `fuse_to_svdquant_linear` (line 42) and `add_comfy_cast_weights_attr` (line 27): neither name exists in the core repository (measured: 0 matches).
   - The fast-disk kwarg of `ZImageModelPatcher.__init__`.
   - The `comfy.ldm.qwen_image.model.apply_rotary_emb` alias injection.
   - `comfy.cmd` and `comfy.model_downloader` are absent from the ComfyUI checkout on this host (measured on ComfyUI 0.49.0 on 2026-12-21 and on ComfyUI 0.50.0 on 2026-12-28); the plugin skips them silently, which disables its model auto-registration.
   - The core itself has no `comfy` import (measured 2026-12-28: 0 of 74 `.py` files).
4. Out of scope, removing QL patches. That is a separate instruction, after the core-side fixes land.

## 2. Measured Baseline (initial baseline 2026-12-21; current v1.3.1.post1 values noted in Revision 5 / inline)

### 2.1 Validation Host Environment (v1.3.1 baseline, measured 2026-12-21)

- Historical (2026-12-21): Python 3.14.11, torch 2.15.0+cu134, diffusers 0.43.0, transformers 5.27.1, accelerate 1.16.0, peft 0.22.0, torchvision 0.29.2+cu134, ComfyUI 0.49.0. Current host values were not re-measured on 2026-12-28.
- Installed core (2026-12-21): 1.3.0.dev20261031+cu13.4torch2.15 (cp314 extension). Its Python files equal the repository HEAD except 4 files whose only differences are the comment/docstring link changes of upstream commit `302e0e9` (after newline normalization the installed files match `302e0e9~1` exactly).
- xformers: not installed. triton: not installed.
- Revision 1 recorded the 2026-12-13 state (Python 3.13.17, diffusers 0.36.0, ComfyUI 0.48.2). The values above supersede it.

### 2.2 Fork State

- Upstream canonical repository: `nunchux-ai/nunchaku` (the former `nunchaku-tech` and `nunchaku-ai` names redirect to it).
- The fork's origin has only the `main` branch (re-checked with `git ls-remote --heads origin` on 2026-12-28: only `refs/heads/main` = `0e9be47`); it does not carry the upstream branches listed in Section 2.4.
- Upstream main = `302e0e9` (2026-09-06, doc-link fix only, 44 files; re-checked via `git ls-remote https://github.com/nunchux-ai/nunchaku.git refs/heads/main` on 2026-12-28: still `302e0e97`). The last upstream commit that changed core library code is `92e4695` (2026-02-12, `fix: remove the unnecessary memory free`); `8f41840` (2026-03-05) only edits a workflow file.
- Upstream tags: v1.2.1 points to `af49f24` (2026-01-24); the latest published upstream (pre)release is v1.3.0dev20260306 (2026-03-06).
- Fork tags/releases (measured 2026-12-28): tag `v1.3.1` -> `37f9db1`, tag `v1.3.1.post1` -> `0e9be47`. GitHub Releases `v1.3.1` (published 2026-12-26T22:55:19Z, body 5,177 chars) and `v1.3.1.post1` (published 2026-12-27T00:57:22Z, body 4,984 chars) are published (draft=false, prerelease=false).
- Fork main at the v1.3.1 baseline (`d03d4ba`, 2026-12-13) = upstream tip + 4 commits; current fork main `0e9be47` is 18 commits after upstream main (`git rev-list --count 302e0e9..0e9be47` = 18, measured 2026-12-28). Baseline commits from `d03d4ba` and later fork commits through `0e9be47` are listed in README "Fork Notes" and in Revision 5:
  - `8267dbb` (2026-10-31): torch 2.15.0+cu134, Python 3.14, 8 GPU generations. 7 files: `setup.py`, `src/interop/torch.cpp`, `src/interop/torch.h`, `nunchaku/csrc/pybind.cpp`, `pyproject.toml`, `scripts/build_windows_wheel.cmd`, `.gitignore`.
  - `2e883ba` (2026-10-31): merge of the upstream doc-link fix.
  - `bb2d8b3` (2026-11-01): `build_linux.sh` and the Linux wheel build md.
  - `d03d4ba` (2026-12-13): revision 1 of this plan.
  - v1.3.1 / v1.3.1.post1 commits after `d03d4ba` (chronological order, `git rev-list --reverse 302e0e9..0e9be47`): `2bd7990`, `0e31e86`, `88a8131`, `56d7d93`, `a4e2f9f`, `22b9f8b`, `37f9db1`, `f649d7c`, `bf95096`, `4741648`, `d110827`, `adbef51`, `c6c4f7d`, `0e9be47`.
- `pyproject.toml` (v1.3.1.post1, measured 2026-12-28): classifiers list Python 3.13 and 3.14 only; `requires-python = ">=3.13"`; runtime dependencies are `accelerate>=1.16`, `torch>=2.16`, `diffusers>=0.43`, `einops`, `huggingface-hub>=2.8`, `peft>=0.22`, `protobuf`, `sentencepiece`, `torchvision>=0.30`, `transformers>=5.27.1`; optional groups are `ci`, `demo`, `dev`, `docs`, `full`. xformers is not declared in any dependency group.
- Version string: `nunchaku/__version__.py` = `1.3.1.post1`; `setup.py` (lines 123-132) appends `+cu<cuda>torch<major.minor>` and appends the date only for `dev` versions.
- Working tree (measured 2026-12-28): apart from this plan document (revision 5 edit, uncommitted), only the 3 third_party submodules report dirty (`Block-Sparse-Attention`, `cutlass`, `spdlog` — pre-existing).

### 2.3 Import Probe (repository source, diffusers 0.43.0 / transformers 5.27.1)

- AST scan on 2026-12-28 (`nunchaku/**/*.py`, 74 `.py` files): 0 direct `diffusers`/`transformers` imports outside `nunchaku/_compat.py` (`offenders: []`).
- 29 modules are listed in `tests/unit/test_compat_imports.py` (`MODULES` length asserted == 29). Import probe on diffusers 0.43.0 passed 29/29 during v1.3.1 and again for the post1 wheels (24 unit tests OK, measured on installed wheels 2026-12-27).
- An import pass proves symbol resolution only.

### 2.4 Upstream Branches (the fork's origin has only `main`)

Heads measured 2026-12-21 (`git ls-remote --heads https://github.com/nunchux-ai/nunchaku.git`); ahead/behind from the GitHub compare API against upstream `main` (`302e0e9`):

| Branch | Tip | Ahead / behind main | Status |
|---|---|---|---|
| `chore/python_abi` | `af49f249` | 0 / 11 | behind main; no commits beyond main |
| `chore/torch2.10-fix` | `414f2195` | 1 / 17 | `git cherry` reports a patch-equivalent commit in upstream main. No action. |
| `docs/links` | `f2443168` | 1 / 1 | same tree as main tip `302e0e9` (tree `9bdf7f68af39`); duplicate "fix some broken links" commit. No action. |
| `feat/demo-log` | `71328b1c` | 0 / 112 | behind main; no commits beyond main |
| `feat/fp16` | `b0544d93` | 0 / 36 | behind main; no commits beyond main |
| `fix/qwen-image-speed` | `658959c4` | 1 / 3 | identical patch to main commit `92e4695` (same diff, index `975dd7d..8df6f5b`). No action. |
| `flexible_block_num` | `bbadd8b7` | 1 / 206 | not merged; compiled-extension change, out of scope (Section 1) |

### 2.5 CI Facts (v1.3.1.post1, re-measured 2026-12-28)

- Guarded with `if: github.repository == 'nunchux-ai/nunchaku'` (grep count 1 per file, 3 in `nightly-build.yaml`): `nightly-build.yaml`, `release-build.yaml`, `build-docs.yaml`, `clean-nightly-releases.yaml`, `close-inactive-issues.yaml`, `reopen-issues.yaml`, `sync-to-private.yaml` (7 workflows). In the fork these jobs are skipped.
- Build jobs of `nightly-build` and `release-build` run on self-hosted runners (`self-hosted` present in both files; matrices measured 2026-12-28: `python: ["3.13", "3.14"]`, `torch: ["2.16", "pre"]`, `cuda: ["13.5"]` in both `nightly-build.yaml` and `release-build.yaml`). `pr-test.yaml` runs on self-hosted GPU runners (`matrix.gpu` = `['5090', '4090']`, `runs-on: [self-hosted, ${{ matrix.gpu }}, test]`). Registered runner count on the fork: **not measured on 2026-12-28** (GitHub `/actions/runners` API returned 401 without a token; 2026-12-21 measurement reported 0).
- `lint.yaml` has no repository guard: `runs-on: ubuntu-latest`, `python-version: '3.13'` (was 3.11 before v1.3.1.post1), `pre-commit run --all-files`, triggered by pushes to main and by pull requests.
- The fork reports Actions enabled and **0 workflow runs** in total (GitHub `/actions/runs` API `total_count` = 0, measured 2026-12-28).
- Build scripts (measured 2026-12-28): `scripts/build_linux_wheel.sh` and `scripts/build_windows_wheel.cmd` support torch `2.16` only (any other value prints `Unsupported TORCH_VERSION ... (supported: 2.16)`); `scripts/build_linux_wheel_torch_nightly.sh` installs the nightly torch from the nightly index with `--pre`.

### 2.6 QL Patch Inventory (reference implementations in `patches/nunchaku_patch.py`, 26,858 bytes)

- `_patched_svdqw4a4_from_linear`: handles `linear.weight is None` and a `device` passed through kwargs.
- `_make_patched_fuse_to_svdquant_linear`: the same fix for the plugin's `fuse_to_svdquant_linear` (plugin target).
- `_safe_copy_params_into`: copies by name first (positional fallback); on a `wtscale` mismatch it resets the value instead of asserting.
- `forward_with_manual_planar_injection`: full replacement of `NunchakuQwenImageTransformerBlock.forward` (see Section 6).
- `apply_qwen_image_apply_rotary_emb_compat`, the stub-module retry and the zimage fast-disk init: plugin-side targets.
- QL reassigns `SVDQW4A4Linear.from_linear` and `copy_params_into` unconditionally, so core-side fixes of the same functions do not break QL.

## 3. P0: Acceptance Harness (implemented)

- **Unit tests**: `tests/unit/` (`unittest` style, runnable with both `pytest` and `python -B -m unittest discover -s tests/unit -t .`), covering `from_linear`, `copy_params_into`, EVA-CLIP SDPA, `torch.load` (`weights_only=True`), `_compat` imports, `qwen_rope_embed`, `apply_lora_scale` and `AWQW4A16Linear` LoRA deltas. No existing tests were modified.
- **Import probe**: 29 modules in `tests/unit/test_compat_imports.py`, plus an AST check that no file outside `nunchaku/_compat.py` imports `diffusers` or `transformers` directly.
- **Acceptance record**: `md/CORE_PYLIB_UPDATE_ACCEPTANCE_2026-12-26.md`.
- **Library target range (v1.3.1.post1)**: `pyproject.toml` requires `requires-python >=3.13`, `torch>=2.16`, `diffusers>=0.43`, `torchvision>=0.30`, `transformers>=5.27.1`. The diffusers 0.36 backward-compatibility range of v1.3.1 was removed by v1.3.1.post1; the suite is verified on diffusers 0.43.0 only.
- **Not run**: the pre-existing GPU/LPIPS tests (`tests/flux/`, `tests/sana/`, `tests/v1/` — pytest is not installed in the validation Python environment and they download FP16 reference models), `python -m nunchaku.test` (no local FLUX.1-schnell nunchaku model), and `pre-commit` (not installed).

## 4. P1: Core Fixes (implemented state)

1. **`SVDQW4A4Linear.from_linear` (`nunchaku/models/linear.py`)**: eager `kwargs.pop` default and hard-coded `device=linear.weight.device` are fixed. With `weight=None`, `torch_dtype` defaults to `torch.bfloat16` (`SVDQW4A4Linear.__init__` default) and `device` falls back to `torch.cuda.current_device()` (CPU when CUDA is unavailable). Explicit `torch_dtype` and `device` kwargs win.
2. **`AWQW4A16Linear.from_linear` and `W4Linear.from_linear`**: verified as non-defective; unchanged.
3. **`copy_params_into` (`nunchaku/utils.py`)**: hardened to match parameters, buffers and `wtscale` attributes by name (positional fallback) and to reset `wtscale` (`1.0` for nvfp4, else `None`) where destination modules have it but source counterparts do not, instead of asserting. QL's runtime override still replaces it while QL patches are loaded; QL-side patch removal is a separate instruction.
4. **EVA-CLIP xformers removal**: xformers imports and the `XFORMERS_IS_AVAILBLE` downgrade removed from `eva_vit_model.py`, `transformer.py` and `model.py`; the `xattn` branches use `torch.nn.functional.scaled_dot_product_attention`. Real EVA02 weights match the manual branch (`max_abs_diff` ~2.16e-7, cosine 1.0).
5. **`factory.py` `torch.load`**: `weights_only=True` passed explicitly.
6. **diffusers >=0.36 compatibility for transformers models** (v1.3.1; superseded by v1.3.1.post1: the 0.36 branches were removed and the signatures now match diffusers 0.43 only — see Revision 5):
   - Z-Image `forward` accepts `joint_attention_kwargs` (0.43) and calls `super().forward` with keyword arguments, while still accepting 0.36-style positional tail arguments `(patch_size, f_patch_size, return_dict)`.
   - QwenImage model `forward` keeps its original 0.36 positional order (`txt_seq_lens` in position 6) and adds `additional_t_cond` at the end. `qwen_rope_embed` selects `max_txt_seq_len` (0.43) or `txt_seq_lens` (0.36). `additional_t_cond` is passed to `time_text_embed` only when the module has `use_additional_t_cond=True`.
   - `NunchakuQwenImageTransformerBlock.forward` adds `modulate_index` at the end and the model forward handles `zero_cond_t` as diffusers 0.43 does.
   - `apply_lora_scale` (`_resolve` re-export of `diffusers.utils.peft_utils.apply_lora_scale` in v1.3.1.post1; in v1.3.1 it had a 0.36 fallback) decorates Z-Image and QwenImage model `forward` so LoRA scale kwargs work.

## 5. P2: Compat Layer for diffusers and transformers (implemented)

- `nunchaku/_compat.py` resolves all symbols formerly imported directly from diffusers/transformers across the 29 modules (`_resolve`, `diffusers`/`transformers`/`__version__` re-exports, `ZImageFeedForward`, `apply_lora_scale`, `compute_text_seq_len_from_mask`, `qwen_rope_embed`).
- **v1.3.1.post1 simplification** (`f649d7c`): single module paths only; the 0.36 fallback implementations of `compute_text_seq_len_from_mask` / `apply_lora_scale` were removed (now plain `_resolve` re-exports of the diffusers symbols); `qwen_rope_embed` uses the current diffusers signature (`max_txt_seq_len`) only; the diffusers `<0.31` version gates were removed; the `transformers` re-export was kept (`bf95096`).
- **Completion gate met**: 29/29 import probe on diffusers 0.43.0; unit tests pass (24 tests).

## 6. P3: Official Hook for LoRA on the QwenImage Modulation Linears (implemented)

- **Hook location**: `AWQW4A16Linear` (`add_lora_delta(lora_down, lora_up, scale=1.0)` and `clear_lora_deltas()`, stored in `lora_deltas` and applied to the `forward` output as `(x @ A^T) @ B^T * scale`).
- **Why on the linear**: both the core QwenImage block and the ComfyUI plugin's own QwenImage block hold `AWQW4A16Linear` instances at `img_mod[1]` and `txt_mod[1]`. Putting the hook on the linear makes it work in both paths, and block `forward` signatures stay unchanged.
- **Boundary with QL**: QL's `forward_with_manual_planar_injection` and `_safe_copy_params_into` monkey patches still overwrite core symbols at runtime while QL loads them. Removing QL-side patches (and wiring QL's LoRA bundle to `add_lora_delta`) is a separate QL task.

## 7. P4: Build and CI Operations (implemented)

- v1.3.1: `scripts/build_linux_wheel.sh` also supported torch 2.14 and 2.15 (with `torchvision` 0.29 / 0.30 and matching `torchaudio`). v1.3.1.post1: the supported stack is restricted to torch 2.16 (`scripts/build_linux_wheel.sh` accepts only `2.16` and exits with `Unsupported TORCH_VERSION` otherwise); the release-build / nightly-build CI matrices are python 3.13, 3.14 × torch 2.16, pre × CUDA 13.5; `scripts/build_all_*`, `scripts/linux_cleanup.sh` and the pre-commit hooks were updated; the dead Docker scripts (`scripts/build_docker.sh`, `scripts/build_docker_torch27.sh`, `scripts/build_docker_torch28.sh`) were removed.
- Upstream GitHub-hosted matrices and guarded workflows are unchanged: the build jobs use self-hosted runners that do not exist on the fork, and 7 workflows are guarded by `github.repository == 'nunchux-ai/nunchaku'`.
- `pr-test.yaml`'s `pytest tests/test_workflows.py` runs inside `test-workspace`, where `tests` is symlinked to `../ComfyUI-nunchaku/tests`, so it points to the plugin's test file and is unchanged.

## 8. P5: Documentation and Version (implemented)

- README "Fork Notes" (current text, measured 2026-12-28, lines 96-103): supported environment is Python 3.13+ and the latest PyTorch at that time (currently `torch 2.16.0+cu135`) for 8 GPU generations; prebuilt wheels linked on Hugging Face `ussoewwin/Nunchaku-Unofficial`. Note (stale link/commit list in README, not modified by this plan): the README links `md/LINUX_WHEEL_BUILD_cu134_torch2.15.0_2026-10-31.md` and `md/WINDOWS_WHEEL_BUILD_cu134_torch2.15.0_2026-12-26.md` and lists "Fork-only commits (through `a4e2f9f`)" (does not list the post1 commits).
- `md/WINDOWS_WHEEL_BUILD_cu134_torch2.15.0_2026-12-26.md` (written for v1.3.1): records the `cu134` / `torch 2.15.0` artifact and lists supported torch versions `2.8, 2.9, 2.10, 2.14, 2.15`, which is outdated for v1.3.1.post1 (`scripts/build_windows_wheel.cmd` now supports `2.16` only; that document is not modified by this plan).
- `tests/README.md`: test setup uses `pip install -e ".[ci]"` / `".[dev]"` instead of the non-existent `tests/requirements.txt`.
- v1.3.1.post1: `md/changelog.md` gained the `[1.3.1.post1] - 2026-12-27` entry with a release-notes link; the GitHub Release `v1.3.1.post1` is published; README wording was updated for the latest-only stack.
- Version: `nunchaku/__version__.py` is `1.3.1.post1` (`setup.py` leaves non-dev versions untouched and appends `+cu<cuda>torch<major.minor>` at build time).

## 9. Upstream Sync Policy

- Upstream main has not moved since 2026-09-06 (`302e0e9`, re-checked 2026-12-28 via `git ls-remote`); the 7 other upstream branch heads are unchanged from Section 2.4 (re-checked 2026-12-28).
- Sync means fetching `nunchux-ai/nunchaku` main and merging it. The fork's `origin` has only `main`.
- No conflict exists today: upstream main (`302e0e9`) is an ancestor of fork HEAD (`0e9be47`, `git merge-base --is-ancestor` verified 2026-12-28; `0e9be47` is 18 commits ahead of `302e0e9`). If the unmerged upstream branch `flexible_block_num` is ever merged, `nunchaku/csrc/pybind.cpp` is touched by both `8267dbb` and `bbadd8b` and is a likely conflict point.

## 10. Execution Order and Gates

P0 through P5 are implemented for v1.3.1 and carried forward in v1.3.1.post1 (latest-only dependency stack; `f649d7c`). 1.3.1.post1 wheels for cp314 and cp313, Windows and Linux, are built and published (CUDA 13.5, torch 2.16.0+cu135, 8 GPU generations, 200 ELF): uploaded to Hugging Face `ussoewwin/Nunchaku-Unofficial` (2026-12-27) with an updated model card. Remaining work is QL-side patch removal (`add_lora_delta` wiring and dropping the block-forward / `from_linear` / `copy_params_into` monkey patches) and, if requested, QL environment installation. Push, tag, release and live deployment happen only on explicit instruction.

## 11. Constraints

1. The plugin and QL import surface stays signature-stable; changes to the core are additive only.
2. No push, tag, release or deployment to a live ComfyUI without explicit instruction.
3. QL-side patch removal is a separate instruction.
4. No compiled-extension changes (`csrc/`, `src/`).
5. No debug code in production files; new tests go under `tests/`.
6. Numeric build parameters use the values already in the scripts (`MAX_JOBS=5` in `build_linux.sh`; the other scripts take it from their argument or their own default).
7. Public repository documents contain no host-specific paths and no internal workflow notes.

## 12. Revision History

### Revision 2 (2026-12-21, corrections against revision 1)

1. Removed host-specific paths and internal addressees from the document. Revision 1 was published with them; the published history is not rewritten.
2. P1: `AWQW4A16Linear.from_linear` and `W4Linear.from_linear` were listed as same-pattern defects ("measured"). They are not; the implementation had not been read.
3. P1: `fuse_to_svdquant_linear` was listed as a core target. It does not exist in the core.
4. P1: `torch.load` was listed as a load risk. The checkpoint loads with the default `weights_only=True`.
5. P1: added the `device`-through-kwargs `TypeError` of `SVDQW4A4Linear.from_linear` (measured) and the fact that the core's own path does not trigger either error.
6. P0: the repository has no `tools/` directory. The existing `tests/` layout and pre-commit are used instead.
7. P2: "14 files" corrected to 29 measured files.
8. P4: the guarded workflows, `sync-to-private.yaml` included, are already skipped in the fork; the build jobs need self-hosted runners; `chore/torch2.10-fix` is already represented in main. The statement that `build/` is kept across builds described a rule of this plan, not the behaviour of the existing scripts, which clear it.
9. P3: corrected module path. The QL replacement also drops `joint_attention_kwargs` and the float16 clip. Core LoRA support is FLUX.1 only.
10. Baseline re-measured (Python 3.14.11, diffusers 0.43.0, ComfyUI 0.49.0); import probe re-run on the repository source (29/29).
11. Upstream name corrected to `nunchux-ai/nunchaku`. "Last substantive development 2026-03-05" corrected: that commit only edits a workflow file; the last core library commit is 2026-02-12.

### Revision 3 (2026-12-21, corrections against revision 2)

1. Section 2.4: heading corrected. The branches listed there are upstream branches; the fork's origin has only `main`. The complete upstream head list is now given (7 branches besides `main`): four were missing from revision 2 (`chore/python_abi`, `docs/links`, `feat/demo-log`, `feat/fp16`). `docs/links` (`f2443168`) has the same tree as main tip `302e0e9` (tree `9bdf7f68af39`), so it is a duplicate of the same snapshot.
2. Section 1.2: the `flexible_block_num` file list was missing `nunchaku/models/transformers/transformer_flux.py`; all 5 files are now listed.
3. Section 2.1: the installed-vs-HEAD note now states the measured relation: for the 4 differing files the installed content matches `302e0e9~1` after newline normalization.
4. Section 2.2 and 2.5: working-tree state now includes this uncommitted document; fork runners and workflow runs are measured as 0 and 0; the "lint unconfirmed" sentence is replaced by the 0-run fact; the nightly linux build script is noted.
5. Section 4 item 1: the standard load path detail is added (`_patch_model(precision=precision, rank=rank)` at line 400, no `device` keyword), which is why the core path does not trigger the `device` `TypeError`.
6. Section 4 item 2: the `AWQW4A16Linear.from_linear` range is corrected from 378-413 to 379-412; the `W4Linear.from_linear` range 146-226 and its single call site are stated.
7. Section 4 item 4: reachability of the `transformer.py` `xattn` branch is now described with the factory wiring (`model.py:192`, `model.py:142-155`, `model.py:108`); the checked-in EVA02 config JSON is cited; the `xops` import wording is corrected.
8. Section 7: added the two ignored local build scripts (`scripts/build_wheel_py313.cmd`, `scripts/build_wheel_py314.cmd`; `.gitignore` lines 229-230); `build_linux.sh` host-specific paths corrected to lines 30 and 54-57.
9. Section 8 item 4: the version string is corrected to the source format `1.3.0dev<YYYYMMDD>+cu..torch..` (packaging normalizes it to `1.3.0.dev<YYYYMMDD>+...`).
10. Section 9: the "known conflict candidate" sentence is replaced by the measured state (upstream main is an ancestor of fork HEAD, so no conflict today) plus the conditional note for `flexible_block_num`.
11. Section 7 item 4: the sentence "Every existing build script clears `build/` before building" was too broad. Only the wheel build scripts that compile in the source tree clear it; the wrapper scripts (`build_all_*`) call them and the docker scripts do not. The sentence now lists those scripts with line numbers.

### Revision 4 (2026-12-26, execution state for v1.3.1)

- **Target library range**: `pyproject.toml` `diffusers>=0.36` is kept, and the code is verified on both diffusers 0.36.0 (backward compatibility) and diffusers 0.43.0 (latest at the time of the work).
  - `QwenEmbedRope` compatibility is handled by `nunchaku._compat.qwen_rope_embed`, which calls `max_txt_seq_len` on 0.43 and `txt_seq_lens` (positional) on 0.36.
  - `NunchakuQwenImageTransformer2DModel.forward` restores the 0.36 positional argument order and appends `additional_t_cond` at the end (additive only).
  - `NunchakuZImageTransformer2DModel.forward` accepts both 0.36 positional order (`patch_size, f_patch_size, return_dict`) and 0.43 keyword / positional order.
  - `@apply_lora_scale` (resolved through `nunchaku/_compat.py` with a fallback for diffusers 0.36) is applied to Z-Image and QwenImage `forward` methods.
  - `NunchakuQwenImageTransformerBlock.forward` gains an additive `modulate_index` parameter and the model forward handles `zero_cond_t` like diffusers 0.43.
- **P1-1 `SVDQW4A4Linear.from_linear`**: fixed in `nunchaku/models/linear.py`. When `weight` is `None` and `torch_dtype` is not passed, it falls back to `torch.bfloat16` (the `SVDQW4A4Linear.__init__` default) instead of raising, and when `device` is omitted it uses `torch.cuda.current_device()` if CUDA is available.
- **P1-3 `copy_params_into`**: hardened in `nunchaku/utils.py` to copy by parameter/buffer name (positional fallback), sync `wtscale` by module name, and reset `wtscale` on destination modules whose source counterpart lacks it instead of asserting. (QL's override still replaces the function at runtime while QL patches are active; QL patch removal is separate.)
- **P3 LoRA hook**: implemented on `AWQW4A16Linear` (`add_lora_delta` / `clear_lora_deltas` / `lora_deltas`, evaluated inside `AWQW4A16Linear.forward` on the output). Because this hook lives on the linear layer, it applies to both the core block and the ComfyUI plugin's own QwenImage block (`img_mod[1]` and `txt_mod[1]` are `AWQW4A16Linear`). QL's block `forward` replacement is not touched by this plan and continues to take effect while QL loads it; QL-side removal remains a separate instruction.
- **P4**: `scripts/build_linux_wheel.sh` now also supports torch 2.14 and 2.15. The upstream GitHub-hosted matrices and guarded workflows are unchanged. Note: `pr-test.yaml`'s `pytest tests/test_workflows.py` runs inside `test-workspace` where `tests` is a symlink to `../ComfyUI-nunchaku/tests`, so it references the plugin's test file and is left unchanged.
- **Verification (measured 2026-12-26)**:
  - unit tests (`python -B -m unittest discover -s tests/unit -t .`): 24 tests OK (see `md/CORE_PYLIB_UPDATE_ACCEPTANCE_2026-12-26.md` for the final run numbers).
  - diffusers 0.36.0 (temporarily extracted in a temporary directory, removed after the run): import probe 29/29 OK; real `QwenEmbedRope` call through `qwen_rope_embed` OK; Z-Image forward with 0.36 positional order OK (finite); QwenImage forward with legacy positional order OK (finite).
  - diffusers 0.43.0: import probe 29/29 OK; Z-Image forward with `joint_attention_kwargs={'scale':0.5}` and positional `return_dict=False` OK (finite); QwenImage forward with pipeline-style keyword arguments OK (finite); FLUX forward OK (finite).
  - Real GPU AWQ LoRA delta on a loaded QwenImage modulation linear: delta matches `(x @ A^T) @ B^T` with cosine 0.9999973, clearing restores the base output.

### Revision 5 (2026-12-28, state for v1.3.1.post1)

- **Supported stack, latest only**: `pyproject.toml` now requires `requires-python >=3.13`, `torch>=2.16`, `diffusers>=0.43`, `torchvision>=0.30`, `transformers>=5.27.1`, plus `accelerate>=1.16`, `huggingface-hub>=2.8`, `peft>=0.22`, `einops`, `protobuf`, `sentencepiece` (classifiers list Python 3.13 and 3.14 only). The diffusers 0.36 backward compatibility of v1.3.1 and its legacy shims were removed (`f649d7c`).
- **Tags and GitHub Releases (measured 2026-12-28)**: tag `v1.3.1` -> commit `37f9db1` (release published 2026-12-26T22:55:19Z, body 5,177 chars); tag `v1.3.1.post1` -> commit `0e9be47` (re-tagged from `d110827` onto the current main HEAD; release published 2026-12-27T00:57:22Z, body 4,984 chars). Both releases are published (`draft=false`, `prerelease=false`).
- **`_compat.py` simplification**: single module paths; `compute_text_seq_len_from_mask` / `apply_lora_scale` are now plain `_resolve` re-exports of the diffusers symbols (the 0.36 fallback implementations were removed); `qwen_rope_embed` uses the current diffusers `QwenEmbedRope(..., max_txt_seq_len=...)` signature only; diffusers `<0.31` version gates were removed; the `transformers` re-export was kept (`bf95096`).
- **Forward signatures**: Z-Image and QwenImage `forward` are aligned with diffusers 0.43 (the QwenImage `txt_seq_lens` legacy parameter and the 0.36 positional tail support were removed).
- **Legacy `hf_hub_download` kwargs removed**: `proxies`, `resume_download`, `force_filename`, `local_dir_use_symlinks` dropped from the `hf_hub_download` call sites (`nunchaku/models/transformers/utils.py`, `nunchaku/merge_safetensors.py`). (Note: `proxies=proxies` still exists once at `utils.py:134` as a keyword argument to `load_config`, not to `hf_hub_download`.)
- **P4 (post1)**: `scripts/build_linux_wheel.sh` and `scripts/build_windows_wheel.cmd` support torch `2.16` only; the release-build / nightly-build CI matrices are python 3.13, 3.14 × torch 2.16, pre × CUDA 13.5; `lint.yaml` pre-commit runs on Python 3.13 (was 3.11); pre-commit hooks updated; the three dead Docker scripts were removed.
- **P5 (post1)**: `nunchaku/__version__.py` = `1.3.1.post1`; `md/changelog.md` `[1.3.1.post1] - 2026-12-27` entry with release-notes link; GitHub Release v1.3.1.post1 published; README supported-environment line updated to Python 3.13+ / `torch 2.16.0+cu135`.
- **Wheels (2026-12-27)**: 1.3.1.post1 cu13.5 torch 2.16 wheels for cp314 and cp313 on Windows and Linux (each: 8 GPU generations / 200 ELF) are uploaded to Hugging Face `ussoewwin/Nunchaku-Unofficial` (sizes and SHA-256 in the HF model card). Verified: 24 unit tests OK and a GPU AWQ smoke test on each wheel.
- **Still open / stale items outside this plan's scope**:
  - QL-side patch removal (unchanged from revision 4).
  - README line 103 still says "Fork-only commits (through `a4e2f9f`)" and README links the cu134/torch 2.15 build docs (`md/LINUX_WHEEL_BUILD_cu134_torch2.15.0_2026-10-31.md`, `md/WINDOWS_WHEEL_BUILD_cu134_torch2.15.0_2026-12-26.md`); `WINDOWS_WHEEL_BUILD` still lists torch `2.8, 2.9, 2.10, 2.14, 2.15`. These files were not modified because no instruction covers them.
  - Section 11 item 6 (`MAX_JOBS=5` in `build_linux.sh`): on WSL this value caused kernel OOM (systemd killed) when building all 8 archs; local builds required `MAX_JOBS=3` (documented separately, `build_linux.sh` not changed by this plan).
