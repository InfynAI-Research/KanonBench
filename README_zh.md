# KanonBench

**基于真实推理 Trace、多形状、多代昇腾芯片的 NPU 算子优化基准与开源认证 AscendC 算子库**

[English](README.md) | [中文说明](README_zh.md) | [arXiv:2612.41831](https://arxiv.org/abs/2612.41831) | [CANN ops-nn](https://atomgit.com/cann/ops-nn/tree/master/experimental) | [CANN ops-math](https://atomgit.com/cann/ops-math/tree/master/experimental)

[![arXiv](https://img.shields.io/badge/arXiv-2612.41831-b31b1b.svg)](https://arxiv.org/abs/2612.41831)
[![CANN ops-nn](https://img.shields.io/badge/CANN-ops--nn%20experimental-007ec6.svg)](https://atomgit.com/cann/ops-nn/tree/master/experimental)
[![CANN ops-math](https://img.shields.io/badge/CANN-ops--math%20experimental-007ec6.svg)](https://atomgit.com/cann/ops-math/tree/master/experimental)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-green.svg)](pyproject.toml)
[![Ascend](https://img.shields.io/badge/Hardware-Ascend_910B2C_%7C_910C_%7C_950PR-orange.svg)](manifests/chips.json)

---

## 核心特色

1. **真实生产 Trace 驱动（覆盖 > 99.5% 设备耗时）**：从 **8 个主流开源大模型推理 Trace**（`Qwen3.8-27B`、`Qwen3.6-35B-A3B`、`GLM-4.7-Flash`、`Nemotron3.5-30B-A3B`、`Gemma4-31B`、`Gemma4-26B-A4B`、`Granite4.2-30B`、`OLMo3.1-32B`）中提取热点算子，完整保留 **Prefill + Decode 混合形状**、**真实数值直方图**、**非连续内存布局（每套件 90+ 用例）**与 **NaN/Inf 边界**。
2. **多用例（Multi-Shape）评测**：平均每个算子包含 **7.7 个代表性形状**（Ascend A2 共 353 用例，Ascend A5 共 341 用例），禁止按评测样例硬编码。
3. **两代架构负载 × 三款昇腾芯片**：
   - **Ascend A2 负载套件（`ascend_a2`，46 计算算子 / 353 用例）**：在 Ascend 910B2C 上采集，由 **Ascend 910B2C (`x86_64`)** 与 **Ascend 910C (`aarch64`)** 同口径共享，实现严格控制变量的同代硬件缩放对照；
   - **Ascend A5 负载套件（`ascend_a5`，44 计算算子 / 341 用例）**：在 **Ascend 950PR (`x86_64`)** 上采集与评测，支持跨代架构演进对照；
   - **三个计分子集**：`lite`（16 算子，L1–L4 每层 4 个，用于快速评估与 CI）、`core`（42 三芯共享核心算子）、`full`（芯片全量计算热点，剔除非计算的 `reshape` 与 `to.device`）。
4. **硬件级配对计时 + 多层防作弊**：
   - 采用随机化 `ABBA`/`BAAB` 平衡块 + `384 MiB` L2 刷清 + `15 ms` DVFS 升频稳态 + 3× 独立新进程确认中位数（`ascend_mspti_balanced_median` 与 `ascend_profiler_balanced_median`）；
   - 静态 AST/C++ 守卫（禁止委托框架计算目标算子、绕过搬运审计或动态加载外部实现）+ ELF64 Ascend 核符号认证 + MSPTI/Profiler 硬件 DMA 审计 + 双输入反记忆化与只读输入校验。
5. **三芯 136 份通过三测的纯 AscendC 参考实现**：位于 [`kernels/`](kernels/)（910B2C 46 个、910C 46 个、950PR 44 个），与评测核心目录物理隔离，既作为强参考基线，也可供 vLLM-Ascend / SGLang-Ascend 等推理引擎直接参考复用。

---

## 参考榜单（`Kanon-AscendC-v1`）

三芯共 136 份实现均通过 Pure AscendC 正确性和硬件验证。使用 CANN 9.2.5、PyTorch 2.10.0 和 torch-npu 2.10.0.post7。每组三次独立测量取中位数，有两组确认时以较低的中位数计分。详见[逐算子成绩](leaderboard/verified_ascendc_v1.md)和[源码与测量清单](kernels/VERIFIED_MANIFEST.json)。

| 芯片 | 负载套件 | 软件栈 | 通过 | `fast_1.0` | `fast_1.2` | `fast_1.5` | `fast_2.0` | 几何均值 (`Cap@10×`) | 加权调和 (`Clamped`) | Lite-16 `≥1×` (几何均值) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ascend 910B2C** | `ascend_a2` (46 算子) | CANN 9.2.5 / PyTorch 2.10 | 46/46 | 46/46 | 39/46 | 27/46 | 17/46 | **2.365×** (`2.073×`) | **2.349×** (`2.349×`) | 16/16 (`2.491×`) |
| **Ascend 910C** | `ascend_a2` (46 算子) | CANN 9.2.5 / PyTorch 2.10 | 46/46 | 46/46 | 39/46 | 27/46 | 19/46 | **2.386×** (`2.136×`) | **2.388×** (`2.388×`) | 16/16 (`2.616×`) |
| **Ascend 950PR** | `ascend_a5` (44 算子) | CANN 9.2.5 / PyTorch 2.10 | 44/44 | 44/44 | 35/44 | 14/44 | 6/44 | **1.663×** (`1.487×`) | **1.555×** (`1.555×`) | 16/16 (`1.410×`) |

> 补充复测中，950PR 的 `aten.to.dtype` 和 `aten.type_as.default` 在部分卡上的三测中位数低于 1×。补测单独列出，未计入发布分数。
>
> **基线锁定与 CANN 上游反哺说明**：`Kanon-AscendC-v1` 榜单的所有加速比均严格以 **CANN 9.2.5** 原厂算子库为基线。由于 KanonBench 定位出的多项核心热点算子优化正持续上游合入 [`cann/ops-nn`](https://atomgit.com/cann/ops-nn/tree/master/experimental) 与 [`cann/ops-math`](https://atomgit.com/cann/ops-math/tree/master/experimental)，合入这些优化后的新版 CANN 原厂基线将明显提速，不宜直接与 `v0.1.0` 倍率跨版本横向对比。

---

## 复现参考结果

在完整源码包根目录执行下列命令。单独安装 wheel 可使用评测器和负载清单。参考内核、源码摘要与排行榜随完整源码包提供。评估从零生成代码的系统时，请隔离参考内核和排行榜。

### 1. 安装和检查

支持 Linux、Python 3.11 及以上。真机评测前先激活昇腾环境。参考环境使用 Python 3.12.16、PyTorch 2.10.0+cpu、torch-npu 2.10.0.post7、CANN 9.2.5、NumPy 1.26.4 和 pybind11 3.1.0。编译还需要 CANN 开发工具、CMake、主机 C++ 编译器和开发头文件。

```bash
python3 -m pip install -e .
kanon-bench verify-manifests
kanon-bench doctor
kanon-bench list --chip 910c --subset smoke
kanon-bench inspect --chip 910c --op aten.silu.default
```

清单校验和负载查询可在 CPU 上执行。真机运行前请检查 `doctor` 列出的工具、设备和隔离状态。

### 2. 单算子三测

按实际芯片将 `chip` 设置为 `ascend910b`、`ascend910c` 或 `ascend950`，用 `device` 指定可见且空闲的逻辑卡。下例直接使用已验证的参考实现。

```bash
chip=ascend910c
device=npu:0
op=aten.silu.default
kanon-bench check --chip "$chip" --op "$op" --candidate "kernels/$chip/$op" --device "$device"
kanon-bench eval --chip "$chip" --op "$op" --candidate "kernels/$chip/$op" \
  --device "$device" --track ascendc --trials 3 --timing-method reference
```

### 3. 批量冒烟、续跑和计分

```bash
kanon-bench eval-suite --chip "$chip" --solutions-dir "kernels/$chip" \
  --output-dir "results/$chip/smoke" --subset smoke --devices "$device" \
  --track ascendc --trials 1 --timing-method reference
kanon-bench score "results/$chip/smoke" --chip "$chip" --subset smoke --format markdown
```

冒烟子集读取芯片清单中的 5 项，每项单测一次。正式复现使用 `--subset full --trials 3`。重复运行会校验并复用匹配的成功记录。异卡独立复验请换用新输出目录并指定 `--no-resume`。加权调和加速比根据算子时间占比估算，端到端吞吐量需要单独实测。

### 4. 开发新算子

```bash
kanon-bench scaffold --chip "$chip" --op "$op" --out ./my_silu --track ascendc
```

脚手架生成接口和占位代码。完成主机绑定与设备核后，再对该目录执行 `check` 和 `eval`。可选的 `check --generalization` 用派生形状做额外正确性检查，结果不计入排行榜。

## 文档与协议

- 论文技术报告：[arXiv:2612.41831](https://arxiv.org/abs/2612.41831)
- CANN 官方开源实验算子仓：[cann/ops-nn（`experimental`）](https://atomgit.com/cann/ops-nn/tree/master/experimental) | [cann/ops-math（`experimental`）](https://atomgit.com/cann/ops-math/tree/master/experimental)
- [三芯真机复现范围、实测结果和波动说明](docs/VALIDATION.md)
- [离线安装、复现命令和问题排查](docs/REPRODUCING.md)
- 评测协议、计时机制、防作弊与语义契约：[`docs/PROTOCOL.md`](docs/PROTOCOL.md)
- 防数据污染与 Canary 声明：[`docs/ANTI_CONTAMINATION.md`](docs/ANTI_CONTAMINATION.md)
- 开源认证算子库说明：[`kernels/README.md`](kernels/README.md)
- 开源协议：[Apache License 2.0](LICENSE)

## 引用（Citation）

如果 **Kanon** 或 **KanonBench** 对你的研究有帮助，欢迎引用我们的论文（[arXiv:2612.41831](https://arxiv.org/abs/2612.41831)）：

```bibtex
@article{infynai2026kanon,
  title         = {Kanon: Infrastructure-Level Recursive Self-Improvement for LLM Accelerator Kernels},
  author        = {{InfynAI Kanon Team}},
  journal       = {arXiv preprint arXiv:2612.41831},
  year          = {2026},
  eprint        = {2612.41831},
  archivePrefix = {arXiv},
  url           = {https://arxiv.org/abs/2612.41831}
}
```
