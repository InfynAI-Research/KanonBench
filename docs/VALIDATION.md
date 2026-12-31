# Release validation for KanonBench 0.1.0

## Scope

The [reference leaderboard](../leaderboard/verified_ascendc_v1.md) is frozen. Release checks cover its 136 source trees, the recorded trial groups, and a hardware sample of **seven operators per chip**. The 21 sampled chip and operator combinations do not establish performance for the other 115 combinations. No reference score was replaced.

For reproduction, follow the [setup and commands](REPRODUCING.md) with a free visible NPU. Hardware checks ran from standalone copies of the source tree using Python 3.12.16, CANN 9.2.5, PyTorch 2.10.0+cpu and torch-npu 2.10.0.post7. The test hosts used isolated workers with seccomp and either Landlock (910B2C) or the DAC fallback (910C and 950PR).

## Hardware results

Each cell shows speedup relative to the native operator using that chip's [reference timing method](../kernels/VERIFIED_MANIFEST.json). The smoke rows and `copy_` use one trial per cell. The two three-trial rows show the median.

| Run | Operator | 910B2C | 910C | 950PR |
|---|---|---:|---:|---:|
| Smoke | `aten.neg.default` | 1.612775× | 1.905581× | 1.623678× |
| Smoke | `aten.pow.Tensor_Scalar` | 3.609623× | 4.128898× | 1.031646× |
| Smoke | `aten.relu.default` | 1.141192× | 1.158310× | 1.019582× |
| Smoke | `aten.silu.default` | 1.514546× | 1.526563× | 1.269137× |
| Smoke | `aten.softplus.default` | 1.338616× | 1.343191× | 1.420224× |
| Single | `aten.copy_.default` | 1.345099× | 1.314664× | 1.354987× |
| Median of three | `aten.linear.default` | 1.199981× | 1.194398× | 1.007043× |
| Earlier diagnostic | `aten.silu.default` | 1.522987× | 1.525646× | 1.216312× |

The release code ran the five smoke operators, a single Profiler trial of `copy_` and three independent MSPTI trials of `linear` on each chip, for **27 timed trials**. The final row records nine additional `silu` trials from an earlier diagnostic run with the same kernel sources and MSPTI, before the CLI gained the `reference` option. The smoke row for `silu` uses the release code.

- All timed cases passed correctness, native artifact loading and device execution checks. The reference collector for `neg` is Profiler on 950PR and MSPTI on both A2 devices.
- The batch run completed 5/5 operators on every chip. Repeating the command preserved the hashes of all 15 operator receipts. In table order, the first runs took 10.2 min, 9.8 min, 52.8 min on one visible device each. Resume times were 0.4 s, 0.3 s, 0.2 s. The JSON output of a separate `score` run matched each batch summary.
- A separate `check --generalization` on `silu` passed 9/9 regular cases on each A2 chip and 10/10 on 950PR, plus 3/3 additional cases on each chip. This probe makes no claim about unseen shapes for other operators.

### Performance variation

The fresh `linear` medians on both A2 chips fell just below 1.2×. The 950PR median was close to 1×. Earlier supplementary checks of `to.dtype` and `type_as.default` on 950PR also fell below 1× on some cards. Keep unrounded medians when testing thresholds. For a comparison with the leaderboard, use three trials and the same collector, then report any independent confirmation groups separately.

## Offline checks

The CPU suite verifies the workload checksums, all 136 implementation hashes and static guards, and recomputes the full, core, lite and cross-chip leaderboard metrics. It also checks resume behavior. An editable install from the full source, a wheel install and an install from the Python source distribution each constructed all 136 evaluation tasks offline, covering 353 cases on each A2 chip and 341 cases on 950PR. Task construction exercises the evaluation inputs and policies without compiling kernels on an NPU.
