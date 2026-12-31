# KanonBench Verified AscendC v1 Reference Leaderboard

Generated on `2026-12-20T22:34:35.147117Z` (UTC).

All 136 Pure AscendC implementations passed the native kernel, ELF64, runtime loading and correctness checks. Speedups use the native PyTorch/CANN baseline on each chip. The [verified manifest](../kernels/VERIFIED_MANIFEST.json) records the source hash and trial scores for each operator.

Each group contains three independent fresh-process measurements. The published score is the lower of the two medians for 84 implementations with two groups. The other 52 have one measured median. Of the 84 repeats, 82 used a different card and two used the same card.

## Three-Chip Overview (Chip-Native Full)

| Chip | SDK Stack | Pass | `fast_1.0` | `fast_1.2` | `fast_1.5` | `fast_2.0` | GeoMean | Capped@10× GeoMean | Weighted Harmonic | Clamped Harmonic | Robust Harmonic (excl. >50×) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Ascend 910B2C** (`ascend910b`) | CANN 9.2.5 / PyTorch 2.10.0 | 46/46 | 46/46 | 39/46 | 27/46 | 17/46 | **2.3651×** | 2.0725× | **2.3489×** | 2.3489× | 2.0200× |
| **Ascend 910C** (`ascend910c`) | CANN 9.2.5 / PyTorch 2.10.0 | 46/46 | 46/46 | 39/46 | 27/46 | 19/46 | **2.3858×** | 2.1356× | **2.3877×** | 2.3877× | 2.0569× |
| **Ascend 950PR** (`ascend950`) | CANN 9.2.5 / PyTorch 2.10.0 | 44/44 | 44/44 | 35/44 | 14/44 | 6/44 | **1.6631×** | 1.4870× | **1.5550×** | 1.5550× | 1.1569× |

## Additional checks on 950PR

These checks used the published source on additional cards and did not change the scores above. Across all chips, 134 of 136 implementations exceeded 1× in every measured group. The two exceptions were `aten.to.dtype` and `aten.type_as.default`.

| Operator | Published | Lowest median including additional checks | Individual trials below 1× |
|---|---:|---:|---:|
| `aten.linear.default` | 1.011554× | 1.007221× | 0/12 |
| `aten.to.dtype` | 1.047580× | 0.967273× | 6/12 |
| `aten.type_as.default` | 1.028170× | 0.976785× | 4/12 |

## Core-42 Cross-Chip Summary & Lite-16 Summary

Across all three chips, 42 of 42 shared operators passed and 42 reached 1× or higher.

| Chip | Core-42 `≥ 1.0×` | Core-42 GeoMean | Core-42 Capped@10× | Lite-16 `≥ 1.0×` | Lite-16 GeoMean | Lite-16 Weighted Harmonic |
|---|---:|---:|---:|---:|---:|---:|
| **Ascend 910B2C** | 42/42 | 2.2198× | 1.9225× | 16/16 | 2.4907× | 2.0677× |
| **Ascend 910C** | 42/42 | 2.2504× | 2.0019× | 16/16 | 2.6165× | 2.1064× |
| **Ascend 950PR** | 42/42 | 1.6372× | 1.4561× | 16/16 | 1.4103× | 1.1547× |

## ascend910b (`ascend_a2` / `full`)

| Metric | Value |
|---|---:|
| Pass Rate | 46 / 46 (100.0%) |
| `fast_1.0` (`≥ 1.0×`) | 46 / 46 (100.0%) |
| `fast_1.2` (`≥ 1.2×`) | 39 / 46 (84.8%) |
| `fast_1.5` (`≥ 1.5×`) | 27 / 46 (58.7%) |
| `fast_2.0` (`≥ 2.0×`) | 17 / 46 (37.0%) |
| Unweighted GeoMean | **2.3651×** |
| Capped@10× GeoMean | 2.0725× |
| Trace-Weighted Harmonic | **2.3489×** (Clamped: 2.3489×) |
| Robust Weighted Harmonic (excl. >50×) | 2.0200× (Clamped: 2.0200×) |

### Breakdown by Stratum (L1–L4)

| Stratum | Passed | `≥ 1.0×` | GeoMean | Capped@10× GeoMean | Weighted Harmonic |
|---|---:|---:|---:|---:|---:|
| L1 | 21/21 | 21 | 1.4922× | 1.4922× | 1.5595× |
| L2 | 9/9 | 9 | 3.2551× | 2.9877× | 7.1519× |
| L3 | 8/8 | 8 | 2.5568× | 2.5463× | 1.9877× |
| L4 | 8/8 | 8 | 5.1172× | 2.6483× | 1.8597× |

### Breakdown by Regime (Non-Micro vs Launch-Bound Micro `< 5 µs`)

| Regime | Passed | `≥ 1.0×` | GeoMean | Clamped GeoMean |
|---|---:|---:|---:|---:|
| Compute / BW-Bound (`≥ 5 µs`) | 36/36 | 36 | 2.8651× | 2.8651× |
| Launch-Bound Micro (`< 5 µs`) | 10/10 | 10 | 1.1858× | 1.1858× |

### Per-Operator Results

| Operator | Stratum | Regime | Weight % | Speedup | Spread % | Timing | Attestation |
|---|---|---|---:|---:|---:|---|---|
| `aten.linear.default` | L4 | std | 32.382 | 1.2013× | 0.67% | `ascend_mspti_balanced_median` | verified |
| `aten.index.Tensor` | L2 | std | 25.360 | 21.6311× | 4.58% | `ascend_profiler_balanced_median` | verified |
| `aten.linalg_solve_triangular.default` | L4 | std | 14.026 | 390.6947× | 0.19% | `ascend_mspti_balanced_median` | verified |
| `aten.scaled_dot_product_attention.default` | L4 | std | 6.619 | 1.7897× | 0.32% | `ascend_mspti_balanced_median` | verified |
| `aten.conv1d.default` | L4 | std | 4.778 | 49.7390× | 0.28% | `ascend_mspti_balanced_median` | verified |
| `aten.mul.Tensor` | L1 | std | 3.838 | 1.6134× | 10.72% | `ascend_mspti_balanced_median` | verified |
| `aten.copy_.default` | L2 | std | 2.001 | 1.3477× | 2.46% | `ascend_profiler_balanced_median` | verified |
| `aten.cat.default` | L2 | std | 1.799 | 1.3259× | 6.71% | `ascend_mspti_balanced_median` | verified |
| `aten.bmm.default` | L4 | std | 1.025 | 1.2139× | 0.87% | `ascend_mspti_balanced_median` | verified |
| `aten.sum.dim_IntList` | L3 | std | 0.989 | 1.7636× | 13.63% | `ascend_mspti_balanced_median` | verified |
| `aten.pow.Tensor_Scalar` | L1 | std | 0.932 | 3.5354× | 1.30% | `ascend_mspti_balanced_median` | verified |
| `aten.to.dtype` | L1 | micro | 0.903 | 1.1509× | 0.90% | `ascend_mspti_balanced_median` | verified |
| `aten.add.Tensor` | L1 | micro | 0.883 | 1.3269× | 0.80% | `ascend_mspti_balanced_median` | verified |
| `aten.mean.dim` | L3 | std | 0.757 | 3.4286× | 1.50% | `ascend_mspti_balanced_median` | verified |
| `aten.topk.default` | L3 | std | 0.574 | 1.7804× | 2.97% | `ascend_mspti_balanced_median` | verified |
| `aten.repeat_interleave.self_int` | L2 | std | 0.514 | 6.1605× | 2.35% | `ascend_mspti_balanced_median` | verified |
| `aten.silu.default` | L1 | std | 0.465 | 1.5083× | 0.63% | `ascend_mspti_balanced_median` | verified |
| `npu.npu_rms_norm.default` | L3 | std | 0.260 | 1.3192× | 5.23% | `ascend_mspti_balanced_median` | verified |
| `aten.neg.default` | L1 | micro | 0.214 | 1.6291× | 1.69% | `ascend_mspti_balanced_median` | verified |
| `aten.rsqrt.default` | L1 | micro | 0.148 | 1.0454× | 0.63% | `ascend_mspti_balanced_median` | verified |
| `aten._grouped_mm.default` | L4 | std | 0.132 | 1.2812× | 1.12% | `ascend_profiler_balanced_median` | verified |
| `aten.matmul.default` | L4 | std | 0.111 | 3.3618× | 5.02% | `ascend_mspti_balanced_median` | verified |
| `aten.sort.default` | L3 | std | 0.093 | 1.8646× | 56.13% | `ascend_mspti_balanced_median` | verified |
| `aten.exp.default` | L1 | micro | 0.075 | 1.0892× | 1.76% | `ascend_mspti_balanced_median` | verified |
| `aten.type_as.default` | L1 | micro | 0.072 | 1.0414× | 1.20% | `ascend_mspti_balanced_median` | verified |
| `aten.square.default` | L1 | std | 0.067 | 2.8269× | 3.82% | `ascend_mspti_balanced_median` | verified |
| `aten.sub.Tensor` | L1 | std | 0.067 | 1.5698× | 1.07% | `ascend_mspti_balanced_median` | verified |
| `aten.contiguous.default` | L2 | std | 0.064 | 2.0726× | 4.58% | `ascend_mspti_balanced_median` | verified |
| `aten.softmax.int` | L3 | std | 0.055 | 1.6506× | 15.26% | `ascend_mspti_balanced_median` | verified |
| `aten.scatter_.value` | L2 | std | 0.053 | 3.5130× | 8.21% | `ascend_profiler_balanced_median` | verified |
| `aten.gather.default` | L2 | std | 0.053 | 2.7341× | 2.28% | `ascend_mspti_balanced_median` | verified |
| `aten.sigmoid.default` | L1 | micro | 0.048 | 1.0340× | 1.48% | `ascend_mspti_balanced_median` | verified |
| `aten.zeros_like.default` | L1 | std | 0.038 | 1.2025× | 1.03% | `ascend_mspti_balanced_median` | verified |
| `aten.softplus.default` | L1 | micro | 0.038 | 1.3437× | 1.96% | `ascend_mspti_balanced_median` | verified |
| `aten.masked_fill.Scalar` | L1 | std | 0.037 | 2.0575× | 6.87% | `ascend_profiler_balanced_median` | verified |
| `aten.div.Tensor` | L1 | std | 0.027 | 1.2351× | 3.25% | `ascend_mspti_balanced_median` | verified |
| `aten.div_.Tensor` | L1 | micro | 0.024 | 1.2411× | 1.10% | `ascend_profiler_balanced_median` | verified |
| `aten.argmax.default` | L3 | std | 0.024 | 4.0435× | 0.98% | `ascend_mspti_balanced_median` | verified |
| `aten.pad.default` | L2 | std | 0.023 | 1.8134× | 0.90% | `ascend_mspti_balanced_median` | verified |
| `aten.gelu.default` | L1 | std | 0.021 | 1.2395× | 0.20% | `ascend_mspti_balanced_median` | verified |
| `aten.relu.default` | L1 | std | 0.020 | 1.1529× | 1.20% | `ascend_mspti_balanced_median` | verified |
| `aten.einsum.default` | L4 | std | 0.018 | 2.1523× | 0.23% | `ascend_mspti_balanced_median` | verified |
| `aten.cumsum.default` | L3 | std | 0.014 | 10.3342× | 0.81% | `ascend_mspti_balanced_median` | verified |
| `aten.bitwise_not.default` | L1 | micro | 0.013 | 1.0810× | 1.98% | `ascend_mspti_balanced_median` | verified |
| `aten.arange.default` | L1 | std | 0.011 | 4.8733× | 1.32% | `ascend_mspti_balanced_median` | verified |
| `aten.embedding.default` | L2 | std | 0.011 | 4.7730× | 1.08% | `ascend_mspti_balanced_median` | verified |

## ascend910c (`ascend_a2` / `full`)

| Metric | Value |
|---|---:|
| Pass Rate | 46 / 46 (100.0%) |
| `fast_1.0` (`≥ 1.0×`) | 46 / 46 (100.0%) |
| `fast_1.2` (`≥ 1.2×`) | 39 / 46 (84.8%) |
| `fast_1.5` (`≥ 1.5×`) | 27 / 46 (58.7%) |
| `fast_2.0` (`≥ 2.0×`) | 19 / 46 (41.3%) |
| Unweighted GeoMean | **2.3858×** |
| Capped@10× GeoMean | 2.1356× |
| Trace-Weighted Harmonic | **2.3877×** (Clamped: 2.3877×) |
| Robust Weighted Harmonic (excl. >50×) | 2.0569× (Clamped: 2.0569×) |

### Breakdown by Stratum (L1–L4)

| Stratum | Passed | `≥ 1.0×` | GeoMean | Capped@10× GeoMean | Weighted Harmonic |
|---|---:|---:|---:|---:|---:|
| L1 | 21/21 | 21 | 1.5418× | 1.5418× | 1.5479× |
| L2 | 9/9 | 9 | 3.3183× | 3.0606× | 6.9433× |
| L3 | 8/8 | 8 | 2.6326× | 2.5734× | 2.1566× |
| L4 | 8/8 | 8 | 4.6927× | 2.7806× | 1.9044× |

### Breakdown by Regime (Non-Micro vs Launch-Bound Micro `< 5 µs`)

| Regime | Passed | `≥ 1.0×` | GeoMean | Clamped GeoMean |
|---|---:|---:|---:|---:|
| Compute / BW-Bound (`≥ 5 µs`) | 36/36 | 36 | 2.8803× | 2.8803× |
| Launch-Bound Micro (`< 5 µs`) | 10/10 | 10 | 1.2111× | 1.2111× |

### Per-Operator Results

| Operator | Stratum | Regime | Weight % | Speedup | Spread % | Timing | Attestation |
|---|---|---|---:|---:|---:|---|---|
| `aten.linear.default` | L4 | std | 32.382 | 1.2005× | 1.01% | `ascend_mspti_balanced_median` | verified |
| `aten.index.Tensor` | L2 | std | 25.360 | 20.7008× | 5.60% | `ascend_profiler_balanced_median` | verified |
| `aten.linalg_solve_triangular.default` | L4 | std | 14.026 | 133.2779× | 0.36% | `ascend_mspti_balanced_median` | verified |
| `aten.scaled_dot_product_attention.default` | L4 | std | 6.619 | 2.2770× | 0.87% | `ascend_mspti_balanced_median` | verified |
| `aten.conv1d.default` | L4 | std | 4.778 | 49.3710× | 6.17% | `ascend_mspti_balanced_median` | verified |
| `aten.mul.Tensor` | L1 | std | 3.838 | 1.5427× | 4.95% | `ascend_mspti_balanced_median` | verified |
| `aten.copy_.default` | L2 | std | 2.001 | 1.3391× | 1.45% | `ascend_profiler_balanced_median` | verified |
| `aten.cat.default` | L2 | std | 1.799 | 1.2637× | 4.11% | `ascend_mspti_balanced_median` | verified |
| `aten.bmm.default` | L4 | std | 1.025 | 1.2625× | 1.72% | `ascend_mspti_balanced_median` | verified |
| `aten.sum.dim_IntList` | L3 | std | 0.989 | 2.2421× | 12.96% | `ascend_mspti_balanced_median` | verified |
| `aten.pow.Tensor_Scalar` | L1 | std | 0.932 | 4.2382× | 0.86% | `ascend_mspti_balanced_median` | verified |
| `aten.to.dtype` | L1 | micro | 0.903 | 1.1560× | 2.05% | `ascend_mspti_balanced_median` | verified |
| `aten.add.Tensor` | L1 | micro | 0.883 | 1.3147× | 2.22% | `ascend_profiler_balanced_median` | verified |
| `aten.mean.dim` | L3 | std | 0.757 | 2.8131× | 5.46% | `ascend_mspti_balanced_median` | verified |
| `aten.topk.default` | L3 | std | 0.574 | 1.7969× | 4.01% | `ascend_mspti_balanced_median` | verified |
| `aten.repeat_interleave.self_int` | L2 | std | 0.514 | 6.1917× | 1.53% | `ascend_mspti_balanced_median` | verified |
| `aten.silu.default` | L1 | std | 0.465 | 1.5108× | 1.98% | `ascend_mspti_balanced_median` | verified |
| `npu.npu_rms_norm.default` | L3 | std | 0.260 | 1.8203× | 2.05% | `ascend_mspti_balanced_median` | verified |
| `aten.neg.default` | L1 | micro | 0.214 | 1.9035× | 1.54% | `ascend_mspti_balanced_median` | verified |
| `aten.rsqrt.default` | L1 | micro | 0.148 | 1.0556× | 1.74% | `ascend_mspti_balanced_median` | verified |
| `aten._grouped_mm.default` | L4 | std | 0.132 | 1.4293× | 5.05% | `ascend_profiler_balanced_median` | verified |
| `aten.matmul.default` | L4 | std | 0.111 | 3.0945× | 3.17% | `ascend_mspti_balanced_median` | verified |
| `aten.sort.default` | L3 | std | 0.093 | 1.3243× | 18.19% | `ascend_mspti_balanced_median` | verified |
| `aten.exp.default` | L1 | micro | 0.075 | 1.0870× | 1.47% | `ascend_profiler_balanced_median` | verified |
| `aten.type_as.default` | L1 | micro | 0.072 | 1.0478× | 1.07% | `ascend_mspti_balanced_median` | verified |
| `aten.square.default` | L1 | std | 0.067 | 3.5198× | 3.16% | `ascend_mspti_balanced_median` | verified |
| `aten.sub.Tensor` | L1 | std | 0.067 | 1.6200× | 1.36% | `ascend_mspti_balanced_median` | verified |
| `aten.contiguous.default` | L2 | std | 0.064 | 2.0689× | 1.50% | `ascend_mspti_balanced_median` | verified |
| `aten.softmax.int` | L3 | std | 0.055 | 1.6656× | 0.70% | `ascend_mspti_balanced_median` | verified |
| `aten.scatter_.value` | L2 | std | 0.053 | 4.2950× | 2.35% | `ascend_profiler_balanced_median` | verified |
| `aten.gather.default` | L2 | std | 0.053 | 2.7750× | 1.51% | `ascend_mspti_balanced_median` | verified |
| `aten.sigmoid.default` | L1 | micro | 0.048 | 1.0421× | 1.08% | `ascend_mspti_balanced_median` | verified |
| `aten.zeros_like.default` | L1 | std | 0.038 | 1.2014× | 0.91% | `ascend_mspti_balanced_median` | verified |
| `aten.softplus.default` | L1 | micro | 0.038 | 1.3694× | 1.73% | `ascend_mspti_balanced_median` | verified |
| `aten.masked_fill.Scalar` | L1 | std | 0.037 | 2.1938× | 2.61% | `ascend_profiler_balanced_median` | verified |
| `aten.div.Tensor` | L1 | std | 0.027 | 1.2723× | 2.71% | `ascend_mspti_balanced_median` | verified |
| `aten.div_.Tensor` | L1 | micro | 0.024 | 1.2467× | 2.19% | `ascend_profiler_balanced_median` | verified |
| `aten.argmax.default` | L3 | std | 0.024 | 4.2269× | 7.63% | `ascend_mspti_balanced_median` | verified |
| `aten.pad.default` | L2 | std | 0.023 | 1.8350× | 0.19% | `ascend_mspti_balanced_median` | verified |
| `aten.gelu.default` | L1 | std | 0.021 | 1.2627× | 0.65% | `ascend_mspti_balanced_median` | verified |
| `aten.relu.default` | L1 | std | 0.020 | 1.1489× | 1.67% | `ascend_mspti_balanced_median` | verified |
| `aten.einsum.default` | L4 | std | 0.018 | 2.3414× | 0.31% | `ascend_mspti_balanced_median` | verified |
| `aten.cumsum.default` | L3 | std | 0.014 | 11.9941× | 0.55% | `ascend_mspti_balanced_median` | verified |
| `aten.bitwise_not.default` | L1 | micro | 0.013 | 1.0976× | 1.58% | `ascend_mspti_balanced_median` | verified |
| `aten.arange.default` | L1 | std | 0.011 | 4.7759× | 0.94% | `ascend_mspti_balanced_median` | verified |
| `aten.embedding.default` | L2 | std | 0.011 | 4.9704× | 1.48% | `ascend_mspti_balanced_median` | verified |

## ascend950 (`ascend_a5` / `full`)

| Metric | Value |
|---|---:|
| Pass Rate | 44 / 44 (100.0%) |
| `fast_1.0` (`≥ 1.0×`) | 44 / 44 (100.0%) |
| `fast_1.2` (`≥ 1.2×`) | 35 / 44 (79.5%) |
| `fast_1.5` (`≥ 1.5×`) | 14 / 44 (31.8%) |
| `fast_2.0` (`≥ 2.0×`) | 6 / 44 (13.6%) |
| Unweighted GeoMean | **1.6631×** |
| Capped@10× GeoMean | 1.4870× |
| Trace-Weighted Harmonic | **1.5550×** (Clamped: 1.5550×) |
| Robust Weighted Harmonic (excl. >50×) | 1.1569× (Clamped: 1.1569×) |

### Breakdown by Stratum (L1–L4)

| Stratum | Passed | `≥ 1.0×` | GeoMean | Capped@10× GeoMean | Weighted Harmonic |
|---|---:|---:|---:|---:|---:|
| L1 | 21/21 | 21 | 1.1954× | 1.1954× | 1.2063× |
| L2 | 9/9 | 9 | 1.8493× | 1.8493× | 1.4929× |
| L3 | 6/6 | 6 | 1.5366× | 1.5366× | 1.4942× |
| L4 | 8/8 | 8 | 3.7265× | 2.0132× | 1.6271× |

### Breakdown by Regime (Non-Micro vs Launch-Bound Micro `< 5 µs`)

| Regime | Passed | `≥ 1.0×` | GeoMean | Clamped GeoMean |
|---|---:|---:|---:|---:|
| Compute / BW-Bound (`≥ 5 µs`) | 23/23 | 23 | 2.1356× | 2.1356× |
| Launch-Bound Micro (`< 5 µs`) | 21/21 | 21 | 1.2646× | 1.2646× |

### Per-Operator Results

| Operator | Stratum | Regime | Weight % | Speedup | Spread % | Timing | Attestation |
|---|---|---|---:|---:|---:|---|---|
| `aten.linear.default` | L4 | std | 42.408 | 1.0116× | 0.02% | `ascend_mspti_balanced_median` | verified |
| `aten.linalg_solve_triangular.default` | L4 | std | 25.513 | 1377.9771× | 0.21% | `ascend_mspti_balanced_median` | verified |
| `aten.scaled_dot_product_attention.default` | L4 | std | 6.626 | 1.9518× | 0.39% | `ascend_mspti_balanced_median` | verified |
| `aten.index.Tensor` | L2 | std | 4.895 | 1.7154× | 1.29% | `ascend_profiler_balanced_median` | verified |
| `aten.mul.Tensor` | L1 | micro | 3.911 | 1.2984× | 6.62% | `ascend_mspti_balanced_median` | verified |
| `aten.copy_.default` | L2 | std | 2.622 | 1.3429× | 0.63% | `ascend_profiler_balanced_median` | verified |
| `aten.cat.default` | L2 | std | 2.577 | 1.2825× | 5.62% | `ascend_mspti_balanced_median` | verified |
| `aten.bmm.default` | L4 | std | 1.701 | 1.0429× | 0.07% | `ascend_mspti_balanced_median` | verified |
| `aten.to.dtype` | L1 | micro | 1.577 | 1.0476× | 8.37% | `ascend_mspti_balanced_median` | verified |
| `aten.add.Tensor` | L1 | micro | 1.497 | 1.2100× | 4.55% | `ascend_mspti_balanced_median` | verified |
| `aten.sum.dim_IntList` | L3 | micro | 0.702 | 1.4590× | 1.10% | `ascend_mspti_balanced_median` | verified |
| `aten.silu.default` | L1 | std | 0.642 | 1.2308× | 0.87% | `ascend_mspti_balanced_median` | verified |
| `aten.mean.dim` | L3 | micro | 0.632 | 1.6297× | 12.16% | `ascend_mspti_balanced_median` | verified |
| `aten.pow.Tensor_Scalar` | L1 | micro | 0.509 | 1.0167× | 0.29% | `ascend_mspti_balanced_median` | verified |
| `aten.conv1d.default` | L4 | std | 0.453 | 2.3520× | 0.50% | `ascend_mspti_balanced_median` | verified |
| `aten.neg.default` | L1 | micro | 0.388 | 1.6005× | 14.96% | `ascend_profiler_balanced_median` | verified |
| `aten.rsqrt.default` | L1 | micro | 0.348 | 1.0970× | 6.99% | `ascend_mspti_balanced_median` | verified |
| `aten.repeat_interleave.self_int` | L2 | micro | 0.293 | 1.6550× | 2.07% | `ascend_mspti_balanced_median` | verified |
| `npu.npu_rms_norm.default` | L3 | std | 0.228 | 1.2055× | 4.38% | `ascend_mspti_balanced_median` | verified |
| `aten.matmul.default` | L4 | std | 0.201 | 2.0161× | 0.77% | `ascend_mspti_balanced_median` | verified |
| `aten.topk.default` | L3 | micro | 0.199 | 1.4742× | 14.16% | `ascend_profiler_balanced_median` | verified |
| `aten._grouped_mm.default` | L4 | std | 0.164 | 1.5811× | 0.69% | `ascend_profiler_balanced_median` | verified |
| `aten.sigmoid.default` | L1 | micro | 0.152 | 1.2813× | 4.29% | `ascend_mspti_balanced_median` | verified |
| `aten.type_as.default` | L1 | micro | 0.146 | 1.0282× | 3.54% | `ascend_mspti_balanced_median` | verified |
| `aten.sub.Tensor` | L1 | micro | 0.145 | 1.2250× | 2.31% | `ascend_mspti_balanced_median` | verified |
| `aten.exp.default` | L1 | micro | 0.132 | 1.0877× | 7.40% | `ascend_mspti_balanced_median` | verified |
| `aten.zeros_like.default` | L1 | micro | 0.111 | 1.2271× | 21.65% | `ascend_mspti_balanced_median` | verified |
| `aten.softplus.default` | L1 | micro | 0.108 | 1.2431× | 16.16% | `ascend_mspti_balanced_median` | verified |
| `aten.div_.Tensor` | L1 | micro | 0.098 | 1.2008× | 13.28% | `ascend_profiler_balanced_median` | verified |
| `aten.scatter_.value` | L2 | std | 0.076 | 4.3873× | 18.68% | `ascend_profiler_balanced_median` | verified |
| `aten.softmax.int` | L3 | std | 0.074 | 2.1183× | 19.80% | `ascend_mspti_balanced_median` | verified |
| `aten.div.Tensor` | L1 | micro | 0.069 | 1.2583× | 6.81% | `ascend_mspti_balanced_median` | verified |
| `aten.contiguous.default` | L2 | std | 0.058 | 1.6429× | 0.89% | `ascend_profiler_balanced_median` | verified |
| `aten.masked_fill.Scalar` | L1 | std | 0.057 | 1.3485× | 8.92% | `ascend_profiler_balanced_median` | verified |
| `aten.gather.default` | L2 | std | 0.039 | 1.3421× | 14.61% | `ascend_mspti_balanced_median` | verified |
| `aten.relu.default` | L1 | std | 0.037 | 1.0636× | 7.66% | `ascend_mspti_balanced_median` | verified |
| `aten.bitwise_not.default` | L1 | micro | 0.037 | 1.1283× | 9.65% | `ascend_mspti_balanced_median` | verified |
| `aten.gelu.default` | L1 | std | 0.035 | 1.2251× | 6.96% | `ascend_mspti_balanced_median` | verified |
| `aten.square.default` | L1 | micro | 0.032 | 1.2095× | 5.29% | `ascend_mspti_balanced_median` | verified |
| `aten.pad.default` | L2 | std | 0.028 | 1.2108× | 0.30% | `ascend_mspti_balanced_median` | verified |
| `aten.einsum.default` | L4 | std | 0.024 | 1.7481× | 0.34% | `ascend_mspti_balanced_median` | verified |
| `aten.mul_.Tensor` | L1 | std | 0.012 | 1.2092× | 4.12% | `ascend_profiler_balanced_median` | verified |
| `aten.isin.Tensor_Tensor` | L2 | std | 0.012 | 4.4161× | 16.50% | `ascend_profiler_balanced_median` | verified |
| `aten.argmax.default` | L3 | micro | 0.010 | 1.4707× | 1.80% | `ascend_mspti_balanced_median` | verified |
