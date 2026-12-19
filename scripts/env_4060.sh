# Source this file from Bash to use the local WSL toolchain.
export ROWBENCH_ROOT=${ROWBENCH_ROOT:-/tmp/rowbench4060}
if [[ ! -x "$ROWBENCH_ROOT/env/bin/python3" || ! -x "$ROWBENCH_ROOT/cuda/bin/nvcc" ]]; then
    echo "Missing Python/CUDA environment under $ROWBENCH_ROOT. See README.md." >&2
    return 1
fi
export PATH="$ROWBENCH_ROOT/env/bin:$ROWBENCH_ROOT/cuda/bin:$PATH"
export PATH="$ROWBENCH_ROOT/nsight/opt/nvidia/nsight-systems/2025.1.3/bin:$PATH"
export ROWBENCH_NSYS_HOME="$ROWBENCH_ROOT/nsys-home"
export PATH="$ROWBENCH_ROOT/nsight/opt/nvidia/nsight-compute/2023.3.1:$PATH"
# Triton bundles cuobjdump and nvdisasm. Keep nvcc's own ptxas first.
export PATH="$PATH:$ROWBENCH_ROOT/env/lib/python3.12/site-packages/triton/backends/nvidia/bin"
export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
export NVCC_PREPEND_FLAGS='-ccbin /usr/bin/clang++-14'
export TRITON_CACHE_DIR="$ROWBENCH_ROOT/triton"
export MPLCONFIGDIR="$ROWBENCH_ROOT/mpl"
export ARCH=sm_89
