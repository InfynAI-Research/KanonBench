# KanonBench

**Trace-Grounded, Multi-Shape, Multi-Generation Ascend NPU Kernel Benchmark & Verified AscendC Kernel Zoo**

[English](README.md) | [中文说明](README_zh.md) | [arXiv:2612.41831](https://arxiv.org/abs/2612.41831) | [CANN ops-nn](https://atomgit.com/cann/ops-nn/tree/master/experimental) | [CANN ops-math](https://atomgit.com/cann/ops-math/tree/master/experimental)

[![arXiv](https://img.shields.io/badge/arXiv-2612.41831-b31b1b.svg)](https://arxiv.org/abs/2612.41831)
[![CANN ops-nn](https://img.shields.io/badge/CANN-ops--nn%20experimental-007ec6.svg)](https://atomgit.com/cann/ops-nn/tree/master/experimental)
[![CANN ops-math](https://img.shields.io/badge/CANN-ops--math%20experimental-007ec6.svg)](https://atomgit.com/cann/ops-math/tree/master/experimental)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.11%2B-green.svg)](pyproject.toml)
[![Ascend](https://img.shields.io/badge/Hardware-Ascend_910B2C_%7C_910C_%7C_950PR-orange.svg)](manifests/chips.json)

---

## What is measured

KanonBench compares custom Ascend kernels with the native PyTorch/CANN operator on multiple input shapes. The workloads come from prefill and decode traces of eight models across 22 inference scenarios. They preserve shape frequencies, value histograms, non-contiguous layouts and floating-point edge cases. Evaluation generates fresh inputs from these descriptions.

| Workload | Devices | Operators | Cases | Sampled operator time covered |
|---|---|---:|---:|---:|
| Ascend A2 | 910B2C (x86_64), 910C (aarch64) | 46 | 353 | 99.676% |
| Ascend A5 | 950PR (x86_64) | 44 | 341 | 99.578% |

The A2 devices share the same workload. Use `core` for 42 operators common to both workloads, `lite` for 16 operators across four complexity levels, or `full` for all operators on one chip. The five-operator `smoke` subset checks the installation.

The repository includes [136 verified AscendC implementations](kernels/). When evaluating a solver from scratch, exclude the reference solutions and leaderboard from its workspace. See the [anti-contamination policy](docs/ANTI_CONTAMINATION.md).

---

## Reference Leaderboard (`Kanon-AscendC-v1`)

All 136 implementations passed the Pure AscendC correctness and hardware checks on CANN 9.2.5, PyTorch 2.10.0 and torch-npu 2.10.0.post7. Each score uses the median of three independent trials. For two confirmation groups, the lower median counts. See the [operator results](leaderboard/verified_ascendc_v1.md) and [source hashes and trials](kernels/VERIFIED_MANIFEST.json).

| Chip | Workload Suite | SDK Stack | Pass | `fast_1.0` | `fast_1.2` | `fast_1.5` | `fast_2.0` | GeoMean (`Cap@10×`) | Weighted Harmonic (`Clamped`) | Lite-16 `≥1×` (GeoMean) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ascend 910B2C** | `ascend_a2` (46 ops) | CANN 9.2.5 / PyTorch 2.10 | 46/46 | 46/46 | 39/46 | 27/46 | 17/46 | **2.365×** (`2.073×`) | **2.349×** (`2.349×`) | 16/16 (`2.491×`) |
| **Ascend 910C** | `ascend_a2` (46 ops) | CANN 9.2.5 / PyTorch 2.10 | 46/46 | 46/46 | 39/46 | 27/46 | 19/46 | **2.386×** (`2.136×`) | **2.388×** (`2.388×`) | 16/16 (`2.616×`) |
| **Ascend 950PR** | `ascend_a5` (44 ops) | CANN 9.2.5 / PyTorch 2.10 | 44/44 | 44/44 | 35/44 | 14/44 | 6/44 | **1.663×** (`1.487×`) | **1.555×** (`1.555×`) | 16/16 (`1.410×`) |

> Additional checks on 950PR found three-trial medians below 1× on some cards for `aten.to.dtype` and `aten.type_as.default`. These checks are reported separately from the published scores.
>
> **Baseline & Upstream CANN Note:** All speedups in `Kanon-AscendC-v1` are strictly anchored to the stock **CANN 9.2.5** baseline. Because multiple hotspot kernel optimizations identified by KanonBench are actively being contributed upstream to [`cann/ops-nn`](https://atomgit.com/cann/ops-nn/tree/master/experimental) and [`cann/ops-math`](https://atomgit.com/cann/ops-math/tree/master/experimental), newer CANN releases incorporating those upstream optimizations will have a faster native baseline and are not directly comparable to `v0.1.0` speedup ratios without recalibration.

---

## Reproduce a reference result

Run these commands from the root of the extracted **full source release**. The Python distribution includes the evaluator and workload manifests. The full source release also contains the reference kernels and results.

### 1. Install and inspect

Use Linux and Python 3.11 or newer. For device tests, activate a working Ascend environment before installation. The reference stack used Python 3.12.16, PyTorch 2.10.0+cpu, torch-npu 2.10.0.post7, CANN 9.2.5, NumPy 1.26.4 and pybind11 3.1.0. Native builds require the CANN toolkit, a compatible host C++ compiler, CMake and development headers.

```bash
python3 -m pip install -e .
kanon-bench verify-manifests
kanon-bench doctor
kanon-bench list --chip 910c --subset smoke
kanon-bench inspect --chip 910c --op aten.silu.default
```

The two catalog commands and checksum verification work on CPU. Review the tool and isolation checks in `doctor` before using a device. See [setup and troubleshooting](docs/REPRODUCING.md) for offline installation.

### 2. Run one shipped kernel on a free NPU

Set `chip` to `ascend910b`, `ascend910c` or `ascend950`. Set `device` to a logical ordinal visible to the process. The examples here use the 910C.

```bash
chip=ascend910c
device=npu:0
op=aten.silu.default
kanon-bench check --chip "$chip" --op "$op" --candidate "kernels/$chip/$op" --device "$device"
kanon-bench eval --chip "$chip" --op "$op" --candidate "kernels/$chip/$op" \
  --device "$device" --track ascendc --trials 3 --timing-method reference
```

### 3. Verify the batch and its scores

```bash
kanon-bench eval-suite --chip "$chip" --solutions-dir "kernels/$chip" \
  --output-dir "results/$chip/smoke" --subset smoke --devices "$device" \
  --track ascendc --trials 1 --timing-method reference
kanon-bench score "results/$chip/smoke" --chip "$chip" --subset smoke --format markdown
```

The smoke run uses one trial for diagnostics. Use three trials and `--subset full` for a complete measurement. Pass `--no-resume` and a fresh output directory for an independent repeat. [Reproduction guide](docs/REPRODUCING.md) covers full-suite timing, repeats and how to compare scores. The weighted harmonic mean estimates time saved across trace operators. Application throughput requires a separate end-to-end measurement.

### 4. Develop a new solution

```bash
kanon-bench scaffold --chip "$chip" --op "$op" --out ./my_silu --track ascendc
```

Implement the host binding and device code in the generated workspace before invoking `check` or `eval` on it. Optional `check --generalization` probes additional derived shapes where supported. These checks are excluded from leaderboard timing.

---

## Repository Structure

```text
KanonBench/
├── manifests/              # SHA-256 locked A2 & A5 workload manifests, chips.json, subsets.json
├── src/kanon_bench/      # Standalone CLI, catalog, 4D scoring, scaffold, generalization, and isolated judge
├── kernels/                # 136 verified pure-AscendC reference implementations (910B / 910C / 950PR)
├── leaderboard/            # Audited reference leaderboard (Markdown + JSON)
├── docs/                   # Technical protocol (timing, DMA audit, anti-cheat) & anti-contamination policy
└── tests/                  # Self-contained CPU CI test suite
```

## Tracks & Documentation

| Track | Flag | Rules |
|---|---|---|
| **Pure AscendC** | `--track ascendc` | Native C++/AscendC kernel compiled via `bisheng`, ELF64 kernel symbol required, no target compute delegation to ATen, ACLNN or torch-npu |
| **Kernel DSL** | `--track dsl` | Triton-Ascend kernels, zero PyTorch/CANN operator fallback |
| **Open / Hybrid** | `--track open` | Hybrid AscendC + DSL kernels under the same hardware timing & DMA integrity checks |

- Technical Report: [arXiv:2612.41831](https://arxiv.org/abs/2612.41831)
- Official CANN Upstream Experimental Operators: [cann/ops-nn (`experimental`)](https://atomgit.com/cann/ops-nn/tree/master/experimental) | [cann/ops-math (`experimental`)](https://atomgit.com/cann/ops-math/tree/master/experimental)
- [Three-chip hardware checks and timing variance](docs/VALIDATION.md)
- Full Evaluation Protocol, Timing & Anti-Cheat Specification: [`docs/PROTOCOL.md`](docs/PROTOCOL.md)
- Anti-Contamination & Canary Guidelines: [`docs/ANTI_CONTAMINATION.md`](docs/ANTI_CONTAMINATION.md)
- Reference Kernel Zoo Guide: [`kernels/README.md`](kernels/README.md)

## Running Tests (CPU / No NPU Required)

```bash
PYTHONPATH=src python3 -B -m unittest discover -s tests -v
```

## Citation

If you find **Kanon** or **KanonBench** useful in your research, please cite our paper ([arXiv:2612.41831](https://arxiv.org/abs/2612.41831)):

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

## License

Released under the [Apache License 2.0](LICENSE).
