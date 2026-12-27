#!/bin/bash
set -ex

docker run --rm \
    -v "$(pwd)":/nunchaku \
    pytorch/manylinux2_28-builder:cuda13.5 \
    bash -c "cd /nunchaku && rm -rf *"
