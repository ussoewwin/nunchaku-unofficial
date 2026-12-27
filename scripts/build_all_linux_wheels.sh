#!/bin/bash
# Define the versions for Python, Torch, and CUDA
python_versions=("3.13" "3.14")
torch_versions=("2.16")
cuda_versions=("13.5")

# Loop through all combinations of Python, Torch, and CUDA versions
for python_version in "${python_versions[@]}"; do
  for torch_version in "${torch_versions[@]}"; do
    for cuda_version in "${cuda_versions[@]}"; do
      bash scripts/build_linux_wheel.sh "$python_version" "$torch_version" "$cuda_version"
    done
  done
done
