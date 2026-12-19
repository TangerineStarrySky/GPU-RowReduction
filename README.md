# Softmax 与 RMSNorm 的 GPU 性能分析与优化

**[实验报告](docs/report.pdf) · [实验数据](runs/exp01/)**

本项目在同一张 NVIDIA GeForce RTX 4060 Laptop GPU 上比较朴素 CUDA、Triton 和 PyTorch 的前向性能，分析矩阵行数与行长如何影响并行度和访存效率。在此基础上，为两个算子分别校准 CUDA 归约策略，根据矩阵形状决定每行由一个 Warp（32 个线程）还是一个 Block（256 个线程）处理。

- **查看结果**　[三种实现的基线耗时](runs/exp01/baseline.csv) · [最终验证汇总](runs/exp01/refined/summary.csv) · [逐形状结果](runs/exp01/refined/shapes.csv)
- **离线核验**　运行 `python3 -m rowbench.verify`，无需 GPU。
- **重新测量**　使用[运行脚本](scripts/run.sh)，下文给出环境配置与完整命令。

## 主要结果

下表均为耗时比的几何平均，数值大于 1 表示分母对应的方法更快。前两项比值使用每个算子的 48 种基线形状，后四项使用另外 72 种独立验证形状。

| 算子 | 朴素 / Triton | 朴素 / PyTorch | 朴素 / Block | 朴素 / 三段 | Block / 三段 | 两段 / 三段 |
|---|---:|---:|---:|---:|---:|---:|
| Softmax | 15.33 | 18.27 | 27.52 | 29.85 | 1.081 | 1.004 |
| RMSNorm | 9.95 | 2.46 | 26.03 | 27.94 | 1.062 | 1.009 |

主要加速来自行内并行。固定 Block 已能获得大部分收益，短行有时更适合 Warp。三段规则相对两段规则的平均差异不足 1%，在切换内核的形状上也有退化。阈值和加速比仅适用于本次设备、输入分布与计时条件。

## 实验环境

| 项目 | exp01 配置 |
|---|---|
| 系统与设备 | Ubuntu 24.04 / WSL2，NVIDIA GeForce RTX 4060 Laptop GPU，8 GB，24 SM，计算能力 8.9 |
| 工具链 | NVIDIA 驱动 546.83，nvcc 12.3.107，C++17，GNU Make |
| Python 与框架 | Python 3.12.3，PyTorch 2.5.1+cu121，Triton 3.1.0 |
| 性能分析 | Nsight Systems 2025.1.3，Nsight Compute 2023.3.1 |

可查阅[基线环境与计时参数](runs/exp01/baseline.json)和[采集工具版本](runs/exp01/nsight-baseline/versions.txt)。PyTorch 使用的 CUDA 运行时版本与编译自定义内核的 nvcc 版本分别记录。

## 离线复核与绘图

以下命令均在仓库根目录执行。离线流程只需 Python 3.10 及以上版本和 Matplotlib。`make test` 还需要 GNU Make 和支持 C++17 的编译器。

```bash
python3 -m pip install "matplotlib>=3.6"
python3 -m rowbench.verify
make test
```

核验程序先检查 [45 个数据文件的 SHA-256](runs/exp01/SHA256SUMS)，再从 JSON 和 JSONL 记录重新拟合策略，在临时目录重建并比对 11 张计时表，最后打印上方的加速比。Nsight 分析表只做文件校验。自检包括 C++ 数值测试和 Python 流程测试。

```bash
# 生成逐形状数据表
python3 scripts/paper_assets.py --tables-only

# 同时生成论文图表，需要 Noto Sans CJK SC、微软雅黑或黑体
python3 scripts/paper_assets.py
```

## 在 GPU 上重新运行

### 1. 安装依赖

使用 Linux 或 WSL2，准备 NVIDIA 驱动、含 nvcc 的 CUDA Toolkit、GNU Make 和 C++17 编译器。在 Python 虚拟环境中先安装与显卡和驱动匹配的 CUDA 版 PyTorch，再安装[项目依赖](requirements.txt)。

```bash
python3 -m pip install -r requirements.txt
nvidia-smi
nvcc --version
python3 -c 'import torch, triton; print(torch.__version__, torch.version.cuda, triton.__version__); assert torch.cuda.is_available()'
```

在与 exp01 相同的 Ubuntu 24.04 x86-64 / WSL2 环境下，也可使用[固定版本安装脚本](scripts/prepare_4060.sh)。这条路径需要 Python 3.12 及 venv、clang++-14、g++、make、curl 和 dpkg-deb。脚本下载指定版本的 CUDA 组件、PyTorch、Triton 和 Nsight。新终端需重新加载环境。

```bash
bash scripts/prepare_4060.sh
source scripts/env_4060.sh
```

### 2. 编译与快速检查

```bash
make
python3 -m rowbench smoke --out "runs/smoke-$(date +%Y%m%d-%H%M%S)" --warmup 2 --rounds 3 --repeats 5
```

默认针对本机 GPU 编译。切换架构时可用 `make -B ARCH=sm_89` 强制重编译，按目标设备替换架构号。快速检查覆盖两个算子、三种形状和三种实现，共 18 组。

### 3. 正式计时

```bash
run="runs/$(date +%Y%m%d-%H%M%S)"
bash scripts/run.sh "$run" --full
```

[运行脚本](scripts/run.sh)依次执行自检、编译、GPU 快速检查、边界校验和下表中的计时阶段。省略 `--full` 时只执行到第一轮独立验证并生成报告。每次执行使用一个新目录，避免覆盖已有记录。

| 阶段 | 两个算子合计 | 测量内容 |
|---|---:|---|
| 基线 | 288 组 | 每算子 48 种形状，比较朴素 CUDA、Triton、PyTorch |
| 第一轮校准 | 740 组 | 每算子 150 种形状，测量 Warp、Block、Multi-Block |
| 第一轮独立验证 | 358 组 | 每算子 28 种规则形状和 12 种不规则形状 |
| 探索性补测 | 360 组 | 每算子 15 种中等行数形状，按三种顺序遍历 |
| 追加校准 | 444 组 | 增加 6 种行数，每算子累计 240 种校准形状 |
| 最终独立验证 | 1,728 组 | 每算子 72 种新形状，比较朴素、固定 Block、两段和三段策略，各测三遍 |

主实验共 1,386 组，完整流程共 3,918 组，均不含快速检查和边界校验。可用 `python3 -m rowbench --help` 查看分阶段入口。校准、验证和性能采集应使用相同设备、软件环境及编译产物。

### 4. 采集性能指标

正式计时结束后，在同一终端依次执行。需要 `nsys`、`ncu` 和读取 GPU 性能计数器的权限。两个批量脚本会自动汇总采集结果。

```bash
bash scripts/profile_baseline.sh "$run"
bash scripts/profile_switch.sh "$run"

# 可选，单独采集 Softmax 的 Block 实现
bash scripts/profile.sh "$run" softmax block 384 1536
```

[基线采集](scripts/profile_baseline.sh)覆盖 7 种形状的 42 个配置。[策略采集](scripts/profile_switch.sh)依赖完整流程中的补测数据，覆盖 21 种形状的 42 组 Warp 与 Block 配对。[单次采集](scripts/profile.sh)依次接收实验目录、算子、方法、行数、行长，可追加 `nsys` 或 `ncu` 指定工具。

## 实现与计时口径

- **输入与校验**　连续 FP32 矩阵 `[M, N]`，沿最后一维计算。要求 `M > 0`、`1 ≤ N ≤ 32768`、`M × N < 2³¹`。随机种子为 2026。所有实现使用同一输入，RMSNorm 使用相同的非恒定权重和 ε = 10⁻⁶。逐元素对照 FP64 参考值，误差限为 `1e-6 + 1e-4 × abs(ref)`。
- **线程分工**　朴素 CUDA 每线程处理一行。Warp 每行 32 个线程，每块 8 行。Block 每行 256 个线程。Multi-Block 将一行按 2,048 列分段，只有一段时复用 Block 的测量。
- **选择规则**　两段和三段指行数 M 的取值区间数。每次调用先按 M 找到区间，再按 N 选择内核。[两段规则](runs/exp01/policy.json)由两个算子共用，[三段规则](runs/exp01/refined/policy.json)按算子分别拟合。重新测量时从本次校准数据拟合阈值。
- **计时**　预热 10 次，轮换执行顺序测量 10 轮。每轮使用 CUDA Event 记录连续 50 次前向的总时间，除以 50 后取各轮中位数，单位为 μs。主机时间单独测量。CUDA 与 Triton 预分配输出，PyTorch 使用原生返回值。
- **最终比较**　每种形状先在正序、逆序和随机顺序三遍中分别计算配对耗时比，取中位数后跨形状取几何平均。单内核时间与连续调用时间分开报告。

## 代码与数据索引

| 内容 | 入口 |
|---|---|
| CUDA 实现 | [内核与启动逻辑](cuda/rows.cu) · [行内归约](cuda/reduce.cuh) · [朴素实现](cuda/naive.h) |
| 三种实现与计时 | [后端封装](rowbench/backends.py) · [Triton 内核](rowbench/kernels.py) · [正确性与计时](rowbench/experiment.py) |
| 采样与校准 | [形状集合](rowbench/plan.py) · [两段策略](rowbench/policy.py) · [补测](rowbench/supplement.py) · [三段策略](rowbench/refine.py) |
| 三种实现的基线 | [原始记录](runs/exp01/baseline.jsonl) · [逐形状耗时](runs/exp01/baseline.csv) · [前向调用统计](runs/exp01/nsight-baseline/calls.csv) · [内核指标](runs/exp01/nsight-baseline/kernels.csv) |
| CUDA 归约分析 | [初次校准](runs/exp01/calibrate.jsonl) · [第一轮验证](runs/exp01/holdout.csv) · [补测](runs/exp01/supplement/shapes.csv) · [Warp 与 Block 配对](runs/exp01/nsight-switch/pairs.csv) |
| 最终独立验证 | [采样计划](runs/exp01/refined/plan.json) · [三遍计时](runs/exp01/refined/triples.csv) · [逐形状比较](runs/exp01/refined/shapes.csv) · [分组汇总](runs/exp01/refined/summary.csv) |
