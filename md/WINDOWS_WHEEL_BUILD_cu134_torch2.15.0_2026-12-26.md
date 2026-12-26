# Nunchaku Windows Wheel Build Record (cu134 / torch 2.15.0 / cp314)

Record of the native Windows wheel build inputs and artifact for Nunchaku with CUDA 13.4, PyTorch 2.15.0+cu134, and Python 3.14.

- **Record Date**: 2026-12-26
- **Build Script**: `scripts/build_windows_wheel.cmd`
  - Arguments: `<python_version> <torch_version> <cuda_version> <max_jobs>`
  - Supported torch versions: 2.8, 2.9, 2.10, 2.14, 2.15
  - Supported torch 2.15 toolchain: `torchvision 0.30`, `torchaudio 2.15`, CUDA 13.4
- **Repository Artifact**: `nunchaku/_C.cp314-win_amd64.pyd`
  - Size: 374,550,528 bytes
  - SHA-256: `FB0DEC1EE5EB57FF0297B8BC8B88F93F0F5EC5E829528F62B26597DAECE4D6D9`
  - File time: 2026-10-31 01:26:53
- **Validation Host (measured 2026-12-26)**: Python 3.14.11, torch 2.15.0+cu134, diffusers 0.43.0, transformers 5.27.1
- **Status**: This record documents the existing artifact and build script; no new Windows build was run for this record. On the validation host, the CUDA toolkit directory contains v13.5 only and `nvcc` is not on `PATH`.

---

## 1. Build Procedure

The tracked build script is `scripts/build_windows_wheel.cmd`. From the repository root in a Windows CMD session:

```bat
scripts\build_windows_wheel.cmd <python_version> <torch_version> <cuda_version> <max_jobs>
```

The script performs the following steps:

1. Maps the PyTorch version to `torchvision` and `torchaudio` versions (2.8 to 2.15).
2. Creates and activates a conda environment named `build_env_<python_version>_<torch_version>`.
3. Installs `ninja`, `setuptools`, `wheel`, `build`, and the matching `torch`, `torchvision`, `torchaudio` wheels from the PyTorch CUDA index.
4. Sets `NUNCHAKU_INSTALL_MODE=ALL`, `NUNCHAKU_BUILD_WHEELS=1`, `NVCC_PREPEND_FLAGS=-allow-unsupported-compiler`, and `DISTUTILS_USE_SDK=1`.
5. Removes the `build/` directory and loads the Visual Studio x64 Build Tools environment (`VsDevCmd.bat`).
6. Runs `python -m build --wheel --no-isolation`, then removes the conda environment.

## 2. Artifact

The repository working tree contains the Python 3.14 Windows extension module:

- Path: `nunchaku/_C.cp314-win_amd64.pyd`
- Size: 374,550,528 bytes
- SHA-256: `FB0DEC1EE5EB57FF0297B8BC8B88F93F0F5EC5E829528F62B26597DAECE4D6D9`

The repository-source import probe passed 29/29 modules with this extension module while running on Python 3.14 (see `md/CORE_PYLIB_UPDATE_ACCEPTANCE_2026-12-26.md`).
