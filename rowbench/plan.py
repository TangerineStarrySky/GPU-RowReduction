"""Experiment design. No GPU dependencies."""
from itertools import product

OPS = ("softmax", "rmsnorm")
# Only the three parallel candidates may participate in calibration.
FIXED = ("warp", "block", "multi")
CUDA_METHODS = (*FIXED, "naive")  # ABI order used by launch_rows
BASELINE = ("naive", "triton", "torch")
CUDA_TEST = ("naive", *FIXED, "adaptive")
METHODS = (*CUDA_TEST, "triton", "torch")  # Individual profiler targets
EPS = 1e-6
SEGMENT = 2048
SMOKE = [(4096, 64), (256, 1024), (8, 32768)]
BASELINE_SHAPES = list(product(
    (8, 24, 32, 64, 256, 4096),
    (64, 256, 512, 1024, 2048, 4096, 8192, 16384),
))
CALIBRATION = list(product(
    (1, 8, 24, 32, 48, 64, 256, 512, 2048, 4096),
    (64, 128, 256, 512, 768, 1024, 1536, 2048, 3072, 4096, 8192, 16384, 24576, 28672, 32768),
))
REGULAR_HOLDOUT = list(product(
    (16, 40, 128, 1024),
    (128, 384, 1024, 2048, 8192, 24576, 32768),
))
# Each perturbed input reuses the measurement of its regular control.
CONTROLS = {
    (127, 1024): (128, 1024), (129, 1024): (128, 1024),
    (17, 8192): (16, 8192), (1025, 8192): (1024, 8192),
    (40, 1023): (40, 1024), (40, 1025): (40, 1024),
    (128, 2047): (128, 2048), (128, 2049): (128, 2048),
    (16, 8191): (16, 8192), (16, 8193): (16, 8192),
}
IRREGULAR_HOLDOUT = [*CONTROLS, (777, 3333), (17, 12345)]
HOLDOUT = REGULAR_HOLDOUT + IRREGULAR_HOLDOUT
BOUNDARY = list(product((1, 7, 33), (1, 17, 255, 257, 1025, 2049)))


def effective(strategy, n):
    return "block" if strategy == "multi" and n <= SEGMENT else strategy


STAGES = {
    "smoke": (SMOKE, BASELINE),
    "check": (BOUNDARY, (*BASELINE, *FIXED)),
    "baseline": (BASELINE_SHAPES, BASELINE),
    "calibrate": (CALIBRATION, FIXED),
    "test": (HOLDOUT, CUDA_TEST),
}


def methods_for(stage):
    return STAGES[stage][1]
