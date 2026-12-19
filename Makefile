PYTHON ?= python3
NVCC ?= nvcc
ARCH ?= native
CXX ?= g++
LIB := build/librows.so

.PHONY: all test smoke
all: $(LIB)

build:
	mkdir -p $@

$(LIB): cuda/rows.cu cuda/reduce.cuh cuda/stats.h cuda/naive.h Makefile | build
	@command -v "$(NVCC)" >/dev/null || { echo "nvcc missing. Install CUDA Toolkit, or run make test for CPU checks." >&2; exit 1; }
	$(NVCC) -std=c++17 -O3 -lineinfo -arch=$(ARCH) -Xptxas=-v -Xcompiler=-fPIC -shared $< -o $@

build/test_stats: tests/test_stats.cpp cuda/stats.h cuda/naive.h | build
	$(CXX) -std=c++17 -O2 -Wall -Wextra -Werror -Icuda $< -o $@

test: build/test_stats
	./build/test_stats
	$(PYTHON) -m compileall -q rowbench tests
	$(PYTHON) -m unittest discover -s tests -v

smoke: all
	$(PYTHON) -m rowbench smoke
