@echo off
setlocal enabledelayedexpansion

REM Define Python and Torch versions
set "python_versions=3.13 3.14"
set "torch_versions=2.16"
set "cuda_version=13.5"

REM Iterate over Python and Torch versions
for %%P in (%python_versions%) do (
    for %%T in (%torch_versions%) do (
        echo Building with Python %%P, Torch %%T, CUDA %cuda_version%...
        call scripts\build_windows_wheel.cmd %%P %%T %cuda_version%
    )
)
