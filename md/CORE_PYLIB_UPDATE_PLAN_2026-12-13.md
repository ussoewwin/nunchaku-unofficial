# Nunchaku Core Python Library Update Plan (fork ussoewwin/nunchaku, main `bb2d8b3`)

Update plan for the Nunchaku core library as a Python library (ComfyUI-Nunchaku plugin is out of scope). All evidence below is measured on the actual code and runtime, 2026-12-13.

- **Plan Date**: 2026-12-13
- **Target Repository**: `D:\USERFILES\GitHub\nunchaku` — public fork `ussoewwin/nunchaku`, main = `bb2d8b3`
- **Scope**: Python side of the core library. The ComfyUI-nunchaku plugin is excluded from this plan.
- **Hard Constraint**: the API surface imported by the plugin and by ComfyUI-QwenImageLoraLoader (QL) stays signature-stable — additive changes only
- **Value Center**: resolve at the core what QL currently works around with monkey patches, where the root cause is in the core
- **Execution Mode**: every change is gated by measured acceptance logs; push / tag / release / live ComfyUI deployment happens only on explicit Owner instruction

---

## 1. Scope and Non-Goals

1. Target is the Python side of the core. New C++/csrc features (for example `flexible_block_num` from upstream branch `bbadd8b`) are out of scope.
2. Plugin-side findings are recorded as non-goals here and handled separately: `comfy.cmd` and `comfy.model_downloader` no longer exist in ComfyUI 0.48.2 (measured `ModuleNotFoundError`), which silently disables the plugin's model auto-registration.
3. QL-side patch removal is not part of this plan. It is a separate Owner instruction, after the core-side fixes land.

## 2. Measured Baseline

### 2.1 Runtime Environment (python_embeded)

- Python 3.13.17, torch 2.15.0+cu134, diffusers 0.36.0, transformers 5.27.1, ComfyUI 0.48.2
- Installed nunchaku core extension: `_C.cp313-win_amd64` (1.3.0.dev20261030); the cp314 Linux wheel (1.3.0.dev20261031, 186,014,688 bytes) exists in `dist/` and `D:\USERFILES\whl\`
- xformers is **not** installed (measured `ModuleNotFoundError`)

### 2.2 Fork State

- Upstream `nunchaku-tech/nunchaku` main = `302e0e9` (2026-09-06, docs fix; last substantive development 2026-03-05; last release v1.2.1 2026-01-25)
- Fork main `bb2d8b3` = upstream tip + 3 commits: `8267dbb` (torch 2.15.0+cu134 / py3.14 / 8 GPU generations in setup.py), `2e883ba` (docs merge), `bb2d8b3` (`build_linux.sh` 69 lines + the Linux wheel build md)
- pyproject measured: classifiers already list Python 3.10–3.14; `requires-python = ">=3.10"` with no upper bound; build requires `torch>=2.7`; ci extras pin `transformers==4.55.2` (CI-only). No version edits are planned unless instructed.

### 2.3 Import Probe (diffusers 0.36 / transformers 5.27)

17 internal APIs probed — all present (measured): `apply_rotary_emb_qwen`, `dispatch_attention_fn`, `ZSingleStreamAttnProcessor`, `FluxTransformer2DModel`, `RMSNorm`, `AdaLayerNormZero`, `FeedForward`, `GELU`, `FluxLoraLoaderMixin`, `convert_unet_state_dict_to_peft`, `USE_PEFT_BACKEND`, `scale_lora_layers`, `is_torch_version`, `Transformer2DModelOutput`, `T5Config`, `T5EncoderModel`, `AutoModelForCausalLM`. Most are non-public internal APIs, which motivates P2.

### 2.4 QL Patch Inventory (measured reference implementations)

QL `patches/nunchaku_patch.py` (26,858 bytes measured) contains, among others:

- `_patched_svdqw4a4_from_linear` (replaces `SVDQW4A4Linear.from_linear` for lazy Linear + eager pop-default bug)
- `_make_patched_fuse_to_svdquant_linear` (same fix for the zimage fuse path)
- `_safe_copy_params_into` (hardened `copy_params_into`)
- `forward_with_manual_planar_injection` (full replacement of `NunchakuQwenImageTransformerBlock.forward`)
- `apply_qwen_image_apply_rotary_emb_compat` (comfy `apply_rotary_emb` alias injection), stub-module retry, zimage fast disk init (plugin-side target: `ZImageModelPatcher.__init__`, plugin concern)

QL monkey patches apply by unconditional overwrite, so core fixes do not break QL (measured behavior).

### 2.5 Known Branch Redundancy

Upstream branch `fix/qwen-image-speed` (`658959c`) carries the identical patch to main commit `92e4695` (same diff, index `975dd7d..8df6f5b`, measured) → the branch is redundant; zero work required.

---

## 3. P0 — Acceptance Harness (prerequisite for all changes)

Three local acceptance scripts, placed under `tools/` only — never embedded in production code:

1. **Import probe**: the diffusers/transformers internal API surface used by the core (the 14 measured files' imports, itemized).
2. **Build smoke**: exercise `SVDQW4A4Linear.from_linear` in both forms — lazy Linear (`weight is None`) and a normal `nn.Linear` — covering the 3 sites (`nunchaku/models/linear.py:136`, `:379`, `nunchaku/models/text_encoders/linear.py:147`).
3. **QL compatibility probe**: run the QL `apply_*` patch set unchanged and confirm all patches still apply.

Record a baseline (current main results) as an English md under `md/`.

**Completion gate**: an acceptance log reproducible with one command.

## 4. P1 — Confirmed Bug Fixes (highest value, lowest risk)

| # | Target | Measured evidence |
|---|--------|-------------------|
| 1 | `SVDQW4A4Linear.from_linear` (`nunchaku/models/linear.py:136-157`) | `kwargs.pop("torch_dtype", linear.weight.dtype)` evaluates the default eagerly, so even with `torch_dtype` passed the call raises `AttributeError` when `linear.weight is None` (ComfyUI lazy Linear + disable_weight_init + AIMDO). `device=linear.weight.device` has the same pattern. QL `_patched_svdqw4a4_from_linear` fixes both (measured reference implementation). |
| 2 | Same-pattern `from_linear` at `models/linear.py:379` and `text_encoders/linear.py:147` | Measured same eager-default structure; apply the same fix. |
| 3 | `fuse_to_svdquant_linear` (transformer_zimage side) | QL re-implements it with the identical lazy-Linear / pop-default fix (`_make_patched_fuse_to_svdquant_linear`, measured) → make the core correct. |
| 4 | `utils.copy_params_into` (`nunchaku/utils.py:336`) | Zip-based parameter/buffer copy with a bare `wtscale` assert; QL `_safe_copy_params_into` is the measured hardened reference. Adopt its behavior at the core. |
| 5 | `pulid/eva_clip/factory.py:77` | `torch.load` without `weights_only` (torch >= 2.6 defaults it to `True`); it is the only `torch.load` call in the core (measured). Pass it explicitly. |
| 6 | `pulid/eva_clip` — replace xformers with built-in SDPA (3 files) | See 4.1 below. |

### 4.1 Item 6 detail (xformers → SDPA)

Measured state of the three files:

- `eva_vit_model.py`: lines 29–34 import xformers behind a guard into `XFORMERS_IS_AVAILBLE`; line 231 calls `xops.memory_efficient_attention`; line 452 forces `xattn = False` when xformers is absent → the fused path is silently disabled and every run degrades to the manual attention path.
- `transformer.py`: lines 30–33 set `xops = None` on `ImportError` with **no availability check**; line 157 calls `xops.memory_efficient_attention` in the `xattn` branch → crashes (`NoneType`) whenever a config enables `xattn` there (guard-missing bug).
- `model.py`: line 29 imports `xops` (sets `None` on failure); measured **zero call sites** — import only.
- `factory.py:256`: the EVA02 vision config sets `xattn: True` → the vision tower requires the `xattn` branch.
- xformers is not installed in `python_embeded` (measured `ModuleNotFoundError`).

Replacement: `torch.nn.functional.scaled_dot_product_attention` with the parameter mapping `p=dropout` → `dropout_p`, `scale=scale` → `scale`, `attn_bias=LowerTriangularMask()` → `is_causal=True`; identical math, identical signatures.

Equivalence measured on this torch 2.15 build: SDPA with all needed kwargs vs manual softmax attention on identical inputs → shape match, cosine **1.0000001**.

Honest note: a direct output comparison against xformers itself was **not** performed locally (xformers absent; no new package installs are allowed). Local verification is limited to the SDPA-vs-manual-math equivalence above; a runtime forward check on the replaced files completes acceptance.

**Verification for all P1 items**: for each item, show "current behavior before the fix → behavior after the fix" in the measured log. Expected effect: the ComfyUI lazy Linear path survives without QL patches, and the reasons for the corresponding QL patches disappear (QL-side removal stays a separate instruction).

## 5. P2 — Compat Layer for diffusers/transformers Internal APIs

- 14 measured files import non-public diffusers/transformers APIs (`USE_PEFT_BACKEND`, `apply_rotary_emb_qwen`, `dispatch_attention_fn`, `calculate_shift`, `retrieve_timesteps`, and others).
- Consolidate them into a dedicated `nunchaku/_compat.py` with multi-path import fallback.
- Import-site replacement only — **zero byte changes to existing logic** (separation principle).
- All 17 probe APIs currently exist (measured), so there is no urgency; the value is structural: the next diffusers/transformers upgrade touches one file instead of fourteen.

**Completion gate**: import probe 17/17 maintained + P0 smoke unaffected.

## 6. P3 — Official Hook for LoRA Planar Injection (analysis → design → approval → implementation)

- Measured: QL fully replaces `NunchakuQwenImageTransformerBlock.forward` with `forward_with_manual_planar_injection` (QL `patches/nunchaku_patch.py` L617–660) to support LoRA planar injection.
- **D1 analysis**: measure what the full replacement actually adds over the original forward. No code changes until the analysis completes.
- **D2 design**: propose a core-side official hook (added parameter or a dedicated method; the existing `forward` signature stays unchanged) and obtain Owner approval.
- **D3 implementation**: only after approval.

## 7. P4 — CI and Build Operations

- Update the `nightly-build.yaml` / `release-build.yaml` matrices for torch 2.15 / cp314 (evaluate upstream branch `414f219` torch2.10-fix CI/build changes as reference material).
- `sync-to-private.yaml` is meaningless for a fork → disable candidate (Owner approval required).
- Document the wheel rebuild procedure: existing `build_windows_wheel.cmd`, `MAX_JOBS=5` strictly enforced, the `build/` directory is never deleted (incremental resume).
- `fix/qwen-image-speed` (`658959c`) equals main `92e4695` (measured identical patch) → branch redundant, zero work.

## 8. P5 — Documentation

- README fork deltas in English: torch 2.15.0+cu134, Python 3.14, 8 GPU generations (`sm_75`–`sm_121a`).
- Windows build record md addendum alongside `LINUX_WHEEL_BUILD_cu134_torch2.15.0_2026-10-31.md`.

## 9. Execution Order and Gates

**P0 → P1 → P2 → (P3 analysis may start in parallel; implementation only after approval) → P4 → P5.**

After each phase completes: QL compatibility probe + full-green acceptance log before moving to the next phase.

## 10. Constraints

1. Plugin/QL import surface stays signature-stable; additive-only changes to the core.
2. No push, tag, release, or live ComfyUI deployment without explicit Owner instruction.
3. QL-side patch removal is a separate Owner instruction, not part of this plan.
4. No csrc new features (for example `flexible_block_num` from branch `bbadd8b`).
5. Acceptance/debug tooling lives under `tools/` only; never embedded in production code.
6. Measured numeric parameters only: `MAX_JOBS=5` for wheel builds (established value); no invented numbers.
