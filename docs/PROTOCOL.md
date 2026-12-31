# KanonBench Evaluation Protocol

This document specifies the workload provenance, balanced timing protocol, anti-cheat enforcement, semantic correctness contracts, and 4-dimension scoring methodology used by **KanonBench**.

---

## 1. Workload Architecture & Provenance

KanonBench evaluates **two production-trace workload suites** across **three Ascend NPU chips**:

| Suite | Manifest | Profiled On | Target Chips | Compute Ops | Golden Cases | Device Time Covered |
|---|---|---|---|---:|---:|---:|
| **Ascend A2** | `manifests/ascend_a2.json` | `ascend910b` (84.05 device-hours, 1,864 samples) | `ascend910b`, `ascend910c` | 46 | 353 | 99.676% |
| **Ascend A5** | `manifests/ascend_a5.json` | `ascend950` (21.97 device-hours, 991 samples) | `ascend950` | 44 | 341 | 99.578% |

- **Excluded Non-Compute Operators**: `aten.reshape.default` (zero-copy view/metadata) and `aten.to.device` (host-device bus transfer) are excluded from the compute benchmark suites.
- **Controlled A2 Intra-Generation Comparison**: `ascend910b` (`x86_64`) and `ascend910c` (`aarch64`) intentionally share the locked `ascend_a2.json` manifest (identical shapes, histograms, and weights), isolating hardware architecture and core/bandwidth scaling from workload drift.
- **Complexity Strata (L1–L4)**:
  - **L1**: Elementwise & basic transforms (pointwise math, activations, casts, fills)
  - **L2**: Layout, copy & irregular indexing (`cat`, `copy_`, `pad`, `contiguous`, `index`, `gather`, `scatter_`, `embedding`)
  - **L3**: Reduction, normalization & selection (`sum`, `mean`, `cumsum`, `npu_rms_norm`, `softmax`, `topk`, `sort`, `argmax`)
  - **L4**: Matrix, convolution & composite solvers (`linear`, `bmm`, `matmul`, `_grouped_mm`, `einsum`, `conv1d`, `scaled_dot_product_attention`, `linalg_solve_triangular`)
- **Timing Regime Tagging**: Operators whose median golden case latency is `< 5.0 µs` are tagged `launch_bound_micro` (10 ops in A2, 22 ops in A5) and reported separately alongside `compute_or_bw_bound` (`≥ 5.0 µs`) so micro-kernel launch-floor jitter never obscures compute/bandwidth optimization progress.

---

## 2. Balanced Device Timing

Official KanonBench evaluations use **hardware-timestamped, order-balanced paired execution** inside isolated worker subprocesses (native reference vs. candidate):

1. **`ascend_mspti_balanced_median`** (default for non-mutable pure-compute ops on CANN ≥ 9.2.1):
   - Subscribes natively via `libmspti.so` to `KERNEL`, `MEMSET`, and `MEMCPY` hardware timestamps with zero-drop verification (`msptiActivityGetNumDroppedRecords`).
   - Enforces exact zero-unexplained-DMA histogram auditing (intercepting both synchronous and asynchronous H2D/D2H/D2D/Memset transfers).
2. **`ascend_profiler_balanced_median`** (required for in-place/mutable ops like `copy_`, `scatter_`, `div_`, `mul_`, endogenous-DMA ops like `_grouped_mm`, and configurations without the required MSPTI support):
   - Captures strict `msprof --export=on` `task_time*.csv` (including `AI_CORE`, `AI_VECTOR_CORE`, `MIX_*`, `MEMCPY_ASYNC`, `MEMSET*`) with bounded clock-alignment proofs (`400 / 900 / 1000 µs` window invariant).
3. **Timing Controls (both protocols)**:
   - `384 MiB` L2 cache flush before each measurement;
   - `15 ms` DVFS frequency boost stabilization before timed blocks;
   - Symmetric block warmups + randomized **`ABBA` / `BAAB`** paired block ordering to cancel thermal/frequency drift;
   - **3× Independent Fresh-Process Confirmation**: Official leaderboard entries require three independent fresh-process evaluations per group. For two confirmation groups the lower median counts. Separate supplemental checks are shown alongside the published scores. The selected group determines `spread_pct = (max - min) / median * 100%`.

---

## 3. Defense-in-Depth Anti-Cheat & Competition Tracks

| Track | Required Artifact | Forbidden Calls |
|---|---|---|
| `ascendc` | Compiled `.so` containing verified ELF64 Ascend device kernel symbols (`has_ascend_kernel == true`) + `runtime_verified == true` + `built_artifact_loaded == true` | Target PyTorch op, ATen/ACLNN/torch-npu computation on behalf of the candidate, unaudited transfers, `dlopen`/`dlsym`/dispatch bypass |
| `dsl` | Verified Triton-Ascend / DSL device kernel execution | PyTorch/CANN framework fallback for the target op |
| `open` | Verified custom Ascend device kernel execution (AscendC and/or DSL) | PyTorch/CANN framework fallback for the target op |

Additional runtime integrity checks enforced across all tracks:
- **Dynamic Input Synthesis**: Tensor values are synthesized from empirical manifest histograms on every evaluation using fresh cryptographic seeds (never static hardcoded inputs).
- **Alternate-Input Memoization Trap**: Every case is evaluated on paired distinct primary/alternate inputs with a shared randomized switch point; output caching/memoization fails immediately.
- **Read-Only Input Integrity**: Non-mutable input tensors are SHA-256 verified before and after candidate execution to reject hidden in-place corruption.
- **Process & Device Isolation**: Workers run in isolated sessions (`os_user_jail+landlock+seccomp` as root, `unprivileged+landlock+seccomp` as non-root, the explicitly configured DAC fallback with seccomp on supported hosts, or `bwrap` on CPU) with `LD_PRELOAD` `ascend_device_filter.so` pinning visible NPU device enumeration to the assigned card.

---

## 4. Semantic Correctness Contracts

- **Floating-Point Tolerances (FP32 Oracle for BF16/FP16)**:
  - `float64`: `atol=1e-10, rtol=1e-8`
  - `float32`: `atol=1e-5, rtol=1e-4`
  - `float16`: `atol=2e-3, rtol=2e-3` (checked against FP32-promoted reference oracle)
  - `bfloat16`: `atol=1e-2, rtol=1.6e-2` (checked against FP32-promoted reference oracle)
- **Exact-Value Operators**: Bitwise/layout/indexing/cast ops (`bitwise_not`, `cat`, `contiguous`, `copy_`, `gather`, `index`, `neg`, `pad`, `to`, `type_as`, etc.) require exact bit/element equality (`atol=0, rtol=0`).
- **Layout & Stride Contract**: `aten.contiguous.default` verifies output contiguity and strides (`check_stride=True`).
- **In-Place Contract**: Mutable operators (`copy_`, `div_`, `mul_`, `scatter_`) verify exact destination mutation semantics without corrupting sibling inputs.
- **Unstable Sort Contract**: `aten.sort.default` (`stable=False`) verifies exact sorted values AND verifies that returned indices form a valid permutation mapping `input[indices] == values` along `dim`, rather than enforcing an undocumented tie-breaking order.
- **Optional Generalization Check (`--generalization`)**: Deterministically derives unseen odd-tail and small-edge shapes from manifest schemas to detect shape-overfitted dispatch tables.

---

## 5. Four-Dimension Scoring Methodology

To prevent distortion from extreme operator weights (e.g., `linear` at 32–42%) or pathological baseline outliers (e.g., `linalg_solve_triangular` at `133×–1378×`), `kanon-bench score` always reports four complementary dimensions:

1. **Coverage & Speedup Ladder**: `Pass Rate`, `fast_1.0`, `fast_1.2`, `fast_1.5`, `fast_2.0`.
2. **Equal-Weight Generality**: Overall & per-stratum (`L1`–`L4`) **Unweighted Geometric Mean**, plus **Capped@10× GeoMean** ($\min(s_i, 10)$).
3. **Estimated trace operator time**: **Trace-Weighted Harmonic Speedup** $\sum w_i / \sum (w_i / s_i)$ (both raw and **Clamped@1.0×** assuming safe fallback to native CANN when $s_i < 1.0$), plus **Robust Weighted Harmonic** excluding pathological baseline outliers ($s_i > 50\times$).
4. **Cross-Chip Core-42 Comparison**: Side-by-side pass rate, `≥ 1.0×` retention, and GeoMean strictly on the 42 operators shared across `ascend910b`, `ascend910c`, and `ascend950`.


## 6. Interpreting the release

The fixed reference workload uses `--timing-method reference` to select the published collector per chip and operator. The CLI defaults to `auto` for new submissions. A run in auto mode can retry an initial timing failure using the profiler. Compare like-for-like collectors. See [reproduction details](REPRODUCING.md).

Template parameters may depend on general properties such as dtype, alignment, strides, vector width and on-chip capacity. Enumerating benchmark cases, caching answers and calling the native target operator are forbidden. The shipped reference results cover the evaluated workload. Static checks and derived cases alone cannot establish general correctness for every input.
