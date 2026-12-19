#!/usr/bin/env bash
# Recreate the isolated Ubuntu 24.04 / WSL2 environment if /tmp was cleared.
set -euo pipefail
cd "$(dirname "$0")/.."
export ROWBENCH_ROOT=${ROWBENCH_ROOT:-/tmp/rowbench4060}
root=$ROWBENCH_ROOT
for cmd in python3.12 clang++-14 curl dpkg-deb make g++; do
    command -v "$cmd" >/dev/null || { echo "Missing $cmd" >&2; exit 1; }
done
mkdir -p "$root/cuda"
install_cuda_part() {
    local component=$1 version=$2 digest=$3 filename
    filename="$component-linux-x86_64-$version-archive.tar.xz"
    curl -fLsS --retry 3 "https://developer.download.nvidia.com/compute/cuda/redist/$component/linux-x86_64/$filename" -o "$root/$filename"
    echo "$digest  $root/$filename" | sha256sum --check
    tar -xJf "$root/$filename" --strip-components=1 -C "$root/cuda"
}
if [[ ! -x $root/cuda/bin/nvcc || ! -f $root/cuda/lib64/libcudart.so || ! -d $root/cuda/include/cub ]]; then
    install_cuda_part cuda_nvcc 12.3.107 65dba017ed1dbbe819a6ccc1841a4add4dfbc652603aa89be773888e82a5629e
    install_cuda_part cuda_cudart 12.3.101 e37d478d1e7a10490d55fb87a5ef379a18c648f3010e1d3687c4298ddc3e9e19
    install_cuda_part cuda_cccl 12.3.101 dabd433bbef5f6d1b79f9a7eea909a3c273e20641f07a6a8667f42577462e34d
    if [[ ! -e $root/cuda/lib64 ]]; then ln -s lib "$root/cuda/lib64"; fi
fi
if [[ ! -x $root/env/bin/python3 ]]; then
    python3.12 -m venv --system-site-packages "$root/env"
fi
source scripts/env_4060.sh
if ! python3 -c 'import torch, triton; assert torch.__version__ == "2.5.1+cu121" and triton.__version__ == "3.1.0"'; then
    python3 -m pip install --index-url https://download.pytorch.org/whl/cu121 'torch==2.5.1+cu121' 'triton==3.1.0'
fi
if ! python3 -c 'import matplotlib'; then
    python3 -m pip install 'matplotlib>=3.6'
fi
if [[ ! -x $root/nsight/opt/nvidia/nsight-systems/2025.1.3/bin/nsys || ! -x $root/nsight/opt/nvidia/nsight-compute/2023.3.1/ncu ]]; then
    bash scripts/install_nsight.sh
fi
nvcc --version
nsys --version
ncu --version
cuobjdump --version
echo "Activate in the current shell with: source scripts/env_4060.sh"
