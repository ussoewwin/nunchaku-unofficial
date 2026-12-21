# Nunchaku Core Python Library Update Plan (fork ussoewwin/nunchaku, main `d03d4ba`)

Update plan for the Nunchaku core library as a Python library (ComfyUI-Nunchaku plugin is out of scope). Every statement below is tied to a measurement on the actual code and runtime. Statements that were not measured are marked as such.

- **Plan Date**: 2026-12-13 (revision 1), 2026-12-21 (revision 2: every item re-measured), 2026-12-21 (revision 3: entries re-verified against code, scripts and repository state; corrections in Section 12)
- **Target Repository**: `ussoewwin/nunchaku` (fork of `nunchux-ai/nunchaku`), main = `d03d4ba`. Local `main` = `origin/main`; revisions 2 and 3 of this document are uncommitted working-tree changes.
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
   - `comfy.cmd` and `comfy.model_downloader` are absent from the ComfyUI checkout on this host (ComfyUI 0.49.0, directory listing 2026-12-21; 0.48.2 measured 2026-12-13 with `ModuleNotFoundError`); the plugin skips them silently, which disables its model auto-registration.
   - The core itself has no `comfy` import (measured: 0 of 73 `.py` files).
4. Out of scope, removing QL patches. That is a separate instruction, after the core-side fixes land.

## 2. Measured Baseline (2026-12-21)

### 2.1 Validation Host Environment

- Python 3.14.11, torch 2.15.0+cu134, diffusers 0.43.0, transformers 5.27.1, accelerate 1.16.0, peft 0.22.0, torchvision 0.29.2+cu134, ComfyUI 0.49.0
- Installed core: 1.3.0.dev20261031+cu13.4torch2.15 (cp314 extension). Its Python files equal the repository HEAD except 4 files whose only differences are the comment/docstring link changes of upstream commit `302e0e9` (after newline normalization the installed files match `302e0e9~1` exactly).
- xformers: not installed. triton: not installed.
- Revision 1 recorded the 2026-12-13 state (Python 3.13.17, diffusers 0.36.0, ComfyUI 0.48.2). The values above supersede it.

### 2.2 Fork State

- Upstream canonical repository: `nunchux-ai/nunchaku` (the former `nunchaku-tech` and `nunchaku-ai` names redirect to it).
- The fork's origin has only the `main` branch (measured with `git ls-remote origin`, 2026-12-21); it does not carry the upstream branches listed in Section 2.4.
- Upstream main = `302e0e9` (2026-09-06, doc-link fix only, 44 files). The last upstream commit that changed core library code is `92e4695` (2026-02-12, `fix: remove the unnecessary memory free`); `8f41840` (2026-03-05) only edits a workflow file.
- Tags: v1.2.1 points to `af49f24` (2026-01-24); the latest published (pre)release is v1.3.0dev20260306 (2026-03-06).
- Fork main `d03d4ba` = upstream tip + 4 commits:
  - `8267dbb` (2026-10-31): torch 2.15.0+cu134, Python 3.14, 8 GPU generations. 7 files: `setup.py`, `src/interop/torch.cpp`, `src/interop/torch.h`, `nunchaku/csrc/pybind.cpp`, `pyproject.toml`, `scripts/build_windows_wheel.cmd`, `.gitignore`.
  - `2e883ba` (2026-10-31): merge of the upstream doc-link fix.
  - `bb2d8b3` (2026-11-01): `build_linux.sh` and the Linux wheel build md.
  - `d03d4ba` (2026-12-13): revision 1 of this plan.
- `pyproject.toml`: classifiers list Python 3.10 to 3.14; `requires-python = ">=3.10"` with no upper bound; runtime dependencies include `diffusers>=0.36` and `transformers>=4.54`; optional groups are `ci`, `demo`, `dev`, `docs`, `full`. xformers is not declared in any dependency group.
- Version string: `nunchaku/__version__.py` = `1.3.0dev`; `setup.py` (lines 123-132) appends the build date and `+cu<cuda>torch<major.minor>`.
- Working tree (2026-12-21): apart from this plan document (revision 2/3 edits, uncommitted), only the 3 third_party submodules report dirty (pre-existing).

### 2.3 Import Probe (repository source, diffusers 0.43.0 / transformers 5.27.1)

- 29 of the 73 `.py` files in the core import diffusers or transformers. All 29 modules import successfully from the repository source on the validation host (29/29).
- An import pass proves symbol resolution only. End-to-end generation on diffusers 0.43.0 was not measured.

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

### 2.5 CI Facts

- Guarded with `if: github.repository == 'nunchux-ai/nunchaku'`: nightly-build (first job and both build jobs), release-build (first job; the build jobs follow it through `needs`), build-docs, clean-nightly-releases, close-inactive-issues, reopen-issues, sync-to-private. In the fork these jobs are skipped.
- Build jobs of nightly-build and release-build run on self-hosted runners (`[self-hosted, linux-build]`, `[self-hosted, win-build]`). pr-test runs on self-hosted GPU runners (`5090`, `4090`). The fork has 0 registered runners (API `total_count` 0).
- The release-build matrix is Python 3.10 to 3.13 and torch 2.8, 2.9, 2.10, pre. Python 3.14 and torch 2.15 are not in it.
- `lint.yaml` has no repository guard: pre-commit on Python 3.11, triggered by pushes to main and by pull requests.
- The fork reports Actions enabled and 0 workflow runs in total (measured via the API), so no lint run exists there either.
- `scripts/build_linux_wheel.sh` supports torch 2.8, 2.9 and 2.10 only; `scripts/build_linux_wheel_torch_nightly.sh` installs the nightly torch from the nightly index with `--pre`. `scripts/build_windows_wheel.cmd` additionally supports 2.14 and 2.15 (commit `8267dbb`).

### 2.6 QL Patch Inventory (reference implementations in `patches/nunchaku_patch.py`, 26,858 bytes)

- `_patched_svdqw4a4_from_linear`: handles `linear.weight is None` and a `device` passed through kwargs.
- `_make_patched_fuse_to_svdquant_linear`: the same fix for the plugin's `fuse_to_svdquant_linear` (plugin target).
- `_safe_copy_params_into`: copies by name first (positional fallback); on a `wtscale` mismatch it resets the value instead of asserting.
- `forward_with_manual_planar_injection`: full replacement of `NunchakuQwenImageTransformerBlock.forward` (see Section 6).
- `apply_qwen_image_apply_rotary_emb_compat`, the stub-module retry and the zimage fast-disk init: plugin-side targets.
- QL reassigns `SVDQW4A4Linear.from_linear` and `copy_params_into` unconditionally, so core-side fixes of the same functions do not break QL.

## 3. P0: Acceptance Harness (prerequisite for all changes)

The repository has no `tools/` directory (measured). Acceptance uses the existing structure:

1. **Existing tests** (`tests/`, pytest): `tests/flux/*` (FLUX.1, including dev, Kontext, PuLID and LoRA) and `tests/v1/{flux,qwenimage,sdxl,z_image}`. `tests/README.md` asks for new tests under `tests/` and for leaving existing tests unmodified. `nunchaku/test.py` (`python -m nunchaku.test`) is a FLUX.1-schnell end-to-end smoke.
2. **New unit tests** for each P1 item, added under `tests/` in the existing layout. No debug code in production files.
3. **Pre-commit**: `pre-commit run --all-files` is the lint gate (ruff, isort, black with line length 120, mdformat, yamlfmt, clang-format, pyproject-fmt, doc8, rstcheck and the pre-commit-hooks checks). It must pass before every commit.
4. **Baseline record**: results of the above on current main, written as an English md under `md/` without host-specific paths.

Constraints:

- The existing tests need model downloads (an HF token) and a GPU. They run only when the model files are already available or after explicit confirmation.
- `tests/README.md` refers to `tests/requirements.txt`, which does not exist in the repository (measured). The test dependencies are the `ci` and `dev` extras of `pyproject.toml`.
- Pre-commit was not run for revision 1 of this plan and is not installed on the validation host (not measured for revision 2 either).

**Completion gate**: one command per layer (unit tests, import probe, end-to-end smoke), reproducible on the validation host.

## 4. P1: Core Fixes (reproduced defects first)

1. **`SVDQW4A4Linear.from_linear` (`nunchaku/models/linear.py:136-160`): defect, reproduced on the validation host.**
   - `linear.weight is None` (for example a ComfyUI lazy Linear) raises `AttributeError: 'NoneType' object has no attribute 'dtype'` at line 152, even when `torch_dtype` is passed, because the default argument of `kwargs.pop` is evaluated eagerly.
   - A `device` passed through kwargs with a normal Linear raises `TypeError: ... got multiple values for keyword argument 'device'` at line 153, because the function hard-codes `device=linear.weight.device`.
   - The core's own path triggers neither: the fused linears are created on the meta device (`nunchaku/models/transformers/transformer_qwenimage.py` lines 84-95), and the standard load path passes only `precision` and `rank` (`_patch_model(precision=precision, rank=rank)`, line 400; no `device` keyword). The trigger is an external caller that passes a weight-less Linear, which is the ComfyUI-nunchaku plugin.
   - Reference implementation: QL `_patched_svdqw4a4_from_linear`.
2. **`AWQW4A16Linear.from_linear` (`models/linear.py:379-412`) and `W4Linear.from_linear` (`models/text_encoders/linear.py:146-226`): no defect.**
   - `AWQW4A16Linear.from_linear` takes `torch_dtype` and `device` as explicit keyword arguments and never reads `linear.weight`. Measured: it succeeds with `weight = None`.
   - `W4Linear.from_linear` is the AWQ conversion routine of the T5 text encoder (its only call site is `models/text_encoders/t5_encoder.py:101`). It reads `linear.weight.data` because it quantizes that weight. It is not on the lazy-Linear path.
   - Revision 1 listed both as same-pattern defects. That was wrong; both are removed from the work list.
3. **`copy_params_into` (`nunchaku/utils.py:336-366`): latent, trigger not measured.**
   - Single call site: `nunchaku/models/utils.py:186` (`load_block`, a CPU block into the GPU `buffer_blocks[block_idx % 2]`).
   - Core version: zips parameters, buffers and modules positionally and asserts on a `wtscale` mismatch (`assert not hasattr(md, "wtscale")`).
   - QL version: matches by name first (positional fallback); on a `wtscale` mismatch it sets `md.wtscale` to `1.0` for nvfp4 and to `None` otherwise, instead of asserting. Its docstring names "reusing buffer_blocks during CPU offloading".
   - Whether a supported model produces blocks with differing layouts (which would hit the assertion or copy positionally into the wrong tensors) was not measured. Step 1 of this item is to measure it with a CPU-offload run. The fix follows only if the trigger is reproduced.
4. **EVA-CLIP xformers dependency (`nunchaku/models/pulid/eva_clip/`, 3 files): optional dependency, silently degraded path.**
   - `eva_vit_model.py`: lines 28-34 import xformers behind a guard into `XFORMERS_IS_AVAILBLE`; line 231 calls `xops.memory_efficient_attention(q, k, v, p=self.xattn_drop, scale=self.scale)`; lines 452-453 force `xattn = False` when xformers is absent. `factory.py:256` sets `xattn: True` for the EVA02 vision configuration; the checked-in config `model_configs/EVA02-CLIP-L-14-336.json` carries the same value and sets the text `xattn` to `false`.
   - `transformer.py`: lines 29-32 set `xops = None` on `ImportError` with no availability check; line 157 dereferences `xops` in the `xattn` branch (a crash if reached). Reachability: `_build_text_tower` passes `xattn=text_cfg.xattn` to `TextTransformer` (`model.py:192`), the non-EVA `VisionTransformer` is built without an `xattn` argument (`model.py:142-155`), and the EVA vision tower is `EVAVisionTransformer` (`model.py:108`). The EVA02 `text_cfg` sets `xattn: False` (`factory.py:270`), so the EVA02 configuration does not reach this branch.
   - `model.py`: line 29 imports `xops`; 0 call sites.
   - Measured on the validation host: `XFORMERS_IS_AVAILBLE = False`, `transformer.xops = None`, `model.xops = None`.
   - Equivalence of the two branches for the EVA02 configuration, at code level: `EVAVisionTransformer` defaults to `attn_drop_rate=0.0`, `use_rel_pos_bias=False` and `use_shared_rel_pos_bias=False`, the EVA02 configuration overrides none of them, and its forward never passes `attn_mask` (lines 597-605). With this configuration the manual branch reduces to `softmax(q * scale @ k^T) @ v`, the same math as the `xattn` branch. A numerical comparison of both branches on real weights was not measured.
   - Design constraints for the replacement:
     1. Only the `xattn=True` branch is rewritten to `torch.nn.functional.scaled_dot_product_attention`. The tensors are `(B, N, H, C)` at the call site and need a transpose to `(B, H, N, C)`. The manual branch stays byte-identical.
     2. The downgrade at lines 452-453 is removed only after the EVA02 forward comparison passes.
     3. The module-level `xops` import and the `xops = None` fallback in `transformer.py` are replaced by the SDPA call (and the unused import in `model.py` is dropped), so no path can dereference `None`.
   - Measured so far: SDPA against manual softmax attention on one CPU tensor of shape `(2, 4, 8, 16)`, cosine 1.0000001. SDPA on the real EVA02 shapes and weights was not measured. A comparison against xformers itself is not possible on the validation host (not installed).
5. **`torch.load` at `nunchaku/models/pulid/eva_clip/factory.py:77`: no defect, hardening only.**
   - It is the only `torch.load` call in the core. Measured: the EVA02 checkpoint (856,461,210 bytes, an `OrderedDict` with 712 entries) loads in 2.5 s with the torch 2.15 default `weights_only=True`.
   - Revision 1 listed it as a load risk. No load failure exists. The only change is to pass `weights_only=True` explicitly, so the behaviour stops depending on the torch default.

**Removed from P1**: the plugin-side `fuse_to_svdquant_linear` (not present in the core, Section 1).

**Work order**: item 1, then item 4, then item 5. Item 3 starts with the trigger measurement and only continues if the trigger is reproduced.

**Verification for all P1 items**: a before-and-after measured log per item, plus the P0 gates.

**Expected effect**: item 1 makes the core API accept weight-less linears. Whether the plugin path then works without QL patches is a plugin question and is not claimed here.

## 5. P2: Compat Layer for diffusers and transformers Internal APIs

- 29 files import from diffusers or transformers. Non-public paths in use include `diffusers.models.attention_dispatch`, `diffusers.models.transformers.transformer_flux`, `transformer_qwenimage`, `transformer_z_image`, `diffusers.pipelines.flux.pipeline_flux`, `diffusers.utils.constants`, `diffusers.utils.peft_utils` and `diffusers.utils.state_dict_utils`.
- Consolidate them into a dedicated `nunchaku/_compat.py` with multi-path import fallbacks. Import-site replacement only, zero changes to logic.
- Revision 1 recorded 17/17 probed symbols on diffusers 0.36.0 (2026-12-13); revision 2 measured 29/29 modules on diffusers 0.43.0. There is no urgency; the value is structural.
- **Completion gate**: 29/29 import probe maintained and P0 unit tests unaffected.

## 6. P3: Official Hook for LoRA on the QwenImage Modulation Linears

Measured facts:

- `NunchakuQwenImageTransformerBlock` is defined in `nunchaku/models/transformers/transformer_qwenimage.py:159`. There is no `nunchaku.models.qwenimage` module; QL falls back to a `sys.modules` scan.
- QL's `forward_with_manual_planar_injection` (`patches/nunchaku_patch.py` lines 390-471) is a copy of the core `forward` (lines 218-307) with three differences:
   1. Added: if `img_mod[1]` or `txt_mod[1]` carries a `_nunchaku_lora_bundle` `(A, B)`, the delta `(SiLU(temb) @ A^T) @ B^T` is added to the modulation parameters.
   2. Dropped: `joint_attention_kwargs` is neither accepted nor forwarded to `self.attn` (the last parameter is `timestep_zero_index` instead).
   3. Dropped: the float16 overflow clip of `encoder_hidden_states` and `hidden_states` at the end of the forward.
- The core LoRA package covers FLUX.1 only (`nunchaku/lora/flux/*`). There are no `lora/` entries for QwenImage, SANA, Z-Image, SDXL or FLUX V2.

Work split:

1. **D1 analysis** (no code change): confirm where QL sets `_nunchaku_lora_bundle`, and which weights of a QwenImage LoRA reach the modulation linears (`img_mod[1]` and `txt_mod[1]` are `AWQW4A16Linear`).
2. **D2 design**: a core-side hook that keeps the `forward` signature intact, an additive delta on the modulation linear, so that `joint_attention_kwargs` and the float16 clip keep working. Requires approval before implementation.
3. **D3 implementation**: only after D2 is approved.

## 7. P4: Build and CI Operations

1. Build scripts:
   - `scripts/build_windows_wheel.cmd`: torch 2.8, 2.9, 2.10, 2.14, 2.15; conda environment; `MAX_JOBS` from the fourth argument.
   - `scripts/build_linux_wheel.sh`: torch 2.8, 2.9, 2.10; docker image.
   - `build_linux.sh` (repository root): WSL, Python 3.14, torch 2.15.0+cu134, `TORCH_CUDA_ARCH_LIST="7.5;8.0;8.6;8.9;9.0;10.0;12.0;12.1"`, `MAX_JOBS=5`, `NUNCHAKU_INSTALL_MODE=ALL`.
   - Local, ignored: `scripts/build_wheel_py313.cmd` and `scripts/build_wheel_py314.cmd` exist in the working tree (ignored by `.gitignore` lines 229-230, untracked) and contain host-specific paths; they are not repository content and must not be added.
2. The nightly and release matrices cannot run in the fork (self-hosted runners, repository guard). Editing them has no effect on the fork. Adding torch 2.15 to them would also need a 2.15 branch in `scripts/build_linux_wheel.sh`. Whether to touch the workflow files at all is an open decision; this plan does not change them.
3. The guarded workflows need no change in the fork, `sync-to-private.yaml` included.
4. The wheel build scripts that compile in the source tree clear `build/` before building (`build_linux.sh` line 49, which also clears `dist/`; `scripts/build_linux_wheel.sh` line 31; `scripts/build_linux_wheel_torch_nightly.sh` line 23; `scripts/build_windows_wheel.cmd` line 57; `scripts/build_windows_wheel_torch_nightly.cmd` line 35; the two ignored local scripts also clear it). `build_linux.sh` contains host-specific paths (lines 30 and 54-57). Changing these scripts is a separate decision; this plan does not touch them.
5. `chore/torch2.10-fix` and `fix/qwen-image-speed` are already represented in main (Section 2.4). No action.

## 8. P5: Documentation

1. README fork deltas. The 130-line README has no mention of the fork, torch 2.15, CUDA 13.4 or Python 3.14 (measured). To add: torch 2.15.0+cu134, Python 3.14, 8 GPU generations and the fork-only commits.
2. A Windows build record md, alongside `LINUX_WHEEL_BUILD_cu134_torch2.15.0_2026-10-31.md`.
3. `tests/README.md` points to the non-existent `tests/requirements.txt`; align it with the `ci` and `dev` extras.
4. Version identification: `setup.py` lines 123-132 build the version from `nunchaku/__version__.py` (`1.3.0dev`), append the build date for dev versions and then `+cu<cuda>torch<major.minor>`; the source string is `1.3.0dev<YYYYMMDD>+cu..torch..` (packaging normalizes it to `1.3.0.dev<YYYYMMDD>+...`). Two builds of the same source on different days get different version strings. A fork version scheme is an open decision; this plan does not change the version logic.

## 9. Upstream Sync Policy

- Upstream main has not moved since 2026-09-06 (`302e0e9`).
- Sync means fetching `nunchux-ai/nunchaku` main and merging it. The fork-only commits are the 4 listed in Section 2.2.
- No conflict exists today: upstream main (`302e0e9`) is an ancestor of fork HEAD (`d03d4ba`). If the unmerged upstream branch `flexible_block_num` is ever merged, `nunchaku/csrc/pybind.cpp` is touched by both `8267dbb` and `bbadd8b` and is a likely conflict point.

## 10. Execution Order and Gates

**P0, then P1, then P2, then P4, then P5.** P3 D1 may start in parallel; D3 follows only after D2 is approved.

After each phase: all P0 gates green before the next phase starts.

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
