#!/usr/bin/env bash
# Unpack pinned NVIDIA debs without modifying the system CUDA installation.
set -euo pipefail
root=${ROWBENCH_ROOT:-/tmp/rowbench4060}/nsight
url=https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64
mkdir -p "$root"
cd "$root"
unpack() {
    local file=$1 digest=$2
    if ! echo "$digest  $file" | sha256sum --check --status 2>/dev/null; then
        curl -fLsS --retry 3 -o "$file.part" "$url/$file"
        echo "$digest  $file.part" | sha256sum --check
        mv "$file.part" "$file"
    fi
    dpkg-deb -x "$file" .
}
unpack nsight-systems-2025.1.3_2025.1.3.140-1_amd64.deb \
    77290633afb63a119d53a9f11e2c64cfcc2c3b79a2fb5b4b4e673e1de1dd6836
unpack nsight-compute-2023.3.1_2023.3.1.1-1_amd64.deb \
    114c6d6138e8d46091c9d0a7ac307e62eac014f70f97837a1529eef318f010d6
