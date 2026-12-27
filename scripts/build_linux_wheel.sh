#!/bin/bash
# Modified from https://github.com/sgl-project/sglang/blob/v0.4.10/sgl-kernel/build.sh
set -ex
PYTHON_VERSION=$1
TORCH_VERSION=$2
CUDA_VERSION=$3
MAX_JOBS=${4:-} # optional
PYTHON_ROOT_PATH=/opt/python/cp${PYTHON_VERSION//.}-cp${PYTHON_VERSION//.}

# Set the corresponding versions for TORCHVISION and TORCHAUDIO (latest supported torch only)
if [ "$TORCH_VERSION" == "2.16" ]; then
  TORCHVISION_VERSION="0.30"
  TORCHAUDIO_VERSION=""
else
  echo "Unsupported TORCH_VERSION: $TORCH_VERSION (supported: 2.16)"
  exit 1
fi
echo "TORCH_VERSION is $TORCH_VERSION, setting TORCHVISION_VERSION to $TORCHVISION_VERSION and TORCHAUDIO_VERSION to $TORCHAUDIO_VERSION"
TORCHAUDIO_SPEC=""
if [ -n "$TORCHAUDIO_VERSION" ]; then
  TORCHAUDIO_SPEC=" torchaudio==${TORCHAUDIO_VERSION}"
fi

docker run --rm \
    -v "$(pwd)":/nunchaku \
    pytorch/manylinux2_28-builder:cuda${CUDA_VERSION} \
    bash -c "
    cd /nunchaku && \
    rm -rf build && \
    gcc --version && g++ --version && \
    ${PYTHON_ROOT_PATH}/bin/pip install --no-cache-dir torch==${TORCH_VERSION} torchvision==${TORCHVISION_VERSION}${TORCHAUDIO_SPEC} --index-url https://download.pytorch.org/whl/cu${CUDA_VERSION//.} && \
    ${PYTHON_ROOT_PATH}/bin/pip install build ninja wheel setuptools && \
    export NUNCHAKU_INSTALL_MODE=ALL && \
    export NUNCHAKU_BUILD_WHEELS=1 && \
    export MAX_JOBS=${MAX_JOBS} && \
    ${PYTHON_ROOT_PATH}/bin/python -m build --wheel --no-isolation
    "
