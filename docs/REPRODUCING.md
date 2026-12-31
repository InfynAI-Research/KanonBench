# Reproducing KanonBench 0.1.0

See the [release validation results](VALIDATION.md) for the devices, operators and collectors exercised during release preparation. They are separate from the frozen leaderboard.

## Choose a distribution

Use the complete source archive for the kernel zoo and the reference leaderboard. The wheel and Python source distribution contain the harness, device filter and frozen workload manifests. They omit reference implementations so that an independent solver can work without access to them.

The commands below assume a Linux shell at the root of the full release. Use a writable environment with Python 3.11 or later. CPU-only hosts can verify the release, inspect workloads, scaffold a candidate and run the test suite. Hardware timing and the AscendC correctness gate require a real Ascend device.

```bash
python3 -m pip install -e .
kanon-bench verify-manifests
python3 -B -m unittest discover -s tests -v
```

Offline, with setuptools 78.1.1 or later already installed, use `python3 -m pip install --no-index --no-deps --no-build-isolation -e .`. Alternatively install the accompanying wheel with `python3 -m pip install --no-index --no-deps /path/to/kanon_bench-0.1.0-py3-none-any.whl`. For reference timing with a wheel, export `KANON_BENCH_KERNELS="$PWD/kernels"` from the full source root. To use the source tree without installing anything, set `export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"` and substitute `python3 -B -m kanon_bench` for `kanon-bench`.

When downloading the complete set of release files, run `sha256sum -c SHA256SUMS` in the download directory before extraction. For the full archive alone, compare its `sha256sum` with the matching entry. To check the packaged workloads after extraction, run `kanon-bench verify-manifests`. The CPU tests also check each implementation against its manifest and reconstruct the leaderboard.

## Reference runtime

| Component | Setting |
|---|---|
| Python | 3.12.16 |
| CANN | 9.2.5 toolkit, including AscendC, bisheng, libmspti and msprof |
| PyTorch | 2.10.0+cpu |
| torch-npu | 2.10.0.post7 |
| NumPy / pybind11 | 1.26.4 / 3.1.0 |
| Triton / triton-ascend | 3.6.0 / 3.6.0.post2 in the reference environment |
| Host build tools | CMake, host C/C++ compiler, Python development headers |

The Python package does not install device drivers, firmware, the SDK or a numerical stack. Use the runtime matching your chip and architecture. Activate the CANN environment provided by your installation, including its library paths, before opening a worker. The `default_cann` fields in the locked chip catalog describe the original workloads. The reference leaderboard uses CANN 9.2.5 on all three chips; newer CANN releases that integrate upstreamed hotspot operator optimizations will shift the native stock baseline and should not be compared directly against `v0.1.0` ratios without recalibration.

Run on an isolated test host with device access and writable temporary and cache space. Use one idle NPU per active evaluation. Respect device reservations made by the local scheduler. If a mask is present, the command-line ordinal is relative to that mask. Check the physical mapping before starting. Do not expose credentials or other users' data to submitted code.

```bash
kanon-bench doctor --json
kanon-bench verify-manifests
```

Review Python and SDK versions, compiler availability, visible devices and the NPU isolation mode. A successful manifest check alone does not verify device access. The evaluator needs Linux process isolation and seccomp. On hosts without Landlock, an administrator must assess whether the supported DAC fallback is appropriate for their isolated test environment. Root mode drops worker privileges. Ensure the worker can read the toolchain and access the selected device. Never run untrusted submissions in a shared privileged environment.

## Run on one chip

| Chip | Command-line key | Host | Workload | Full size |
|---|---|---|---|---:|
| 910B2C | `ascend910b` | x86_64 | A2 | 46 |
| 910C | `ascend910c` | aarch64 | A2 | 46 |
| 950PR | `ascend950` | x86_64 | A5 | 44 |

Set the key and visible device once per host. The five smoke operators come from `manifests/chips.json`. They are a diagnostic subset. Use `lite`, `core` or `full` for comparisons.

```bash
chip=ascend910c
device=npu:0
kanon-bench list --chip "$chip" --subset smoke
kanon-bench check --chip "$chip" --op aten.silu.default \
  --candidate "kernels/$chip/aten.silu.default" --device "$device" --generalization
kanon-bench eval-suite --chip "$chip" --subset smoke --devices "$device" \
  --solutions-dir "kernels/$chip" --output-dir "results/$chip/smoke" \
  --timing-method reference --track ascendc --trials 1
kanon-bench score "results/$chip/smoke" --chip "$chip" --subset smoke --format json
```

For a three-process confirmation of one implementation, set the operator name and run the following command. Use `aten.linear.default` for a matrix example or `aten.copy_.default` to exercise the profiler with an in-place operator.

```bash
op=aten.linear.default
mkdir -p "results/$chip/single"
kanon-bench eval --chip "$chip" --device "$device" --op "$op" \
  --candidate "kernels/$chip/$op" --timing-method reference --trials 3 \
  --track ascendc --out "results/$chip/single/$op.json"
```

For full-suite verification, choose an empty directory for each independent measurement group. To run on more than one free device, pass a comma-separated list such as `--devices npu:0,npu:1`. Each operator runs on one device.

```bash
out="results/$chip/full-a"
kanon-bench eval-suite --chip "$chip" --subset full --devices "$device" \
  --solutions-dir "kernels/$chip" --output-dir "$out" \
  --timing-method reference --track ascendc --trials 3
kanon-bench score "$out" --chip "$chip" --subset full --format markdown
```

The output directory contains individual operator receipts, `summary.json` and `summary.md`. Rerun the same command to resume matching successful operators. A different chip, source hash, operator, track, trial count, requested collector, incompatible device set, workload, software stack or evaluator code invalidates reuse. Changes in system load or clock state cannot be detected from a receipt. Use `--no-resume` and a new directory for a fresh comparison. Keep results from different runs separate.

## Interpret the evidence

- `reference` reads the collector recorded for that chip and operator. The reference track uses 111 MSPTI and 25 Profiler measurements across the 136 entries. With `auto`, the evaluated method can differ. Confirm the actual `timing_method` in the receipt.
- Check `candidate_sha256`, `attestation`, `has_ascend_kernel`, `trials_passed`, trial scores and the median against [the reference manifest](../kernels/VERIFIED_MANIFEST.json). Timing is subject to hardware, software and co-tenancy variation. Correctness and attestation are required even when a local result falls below 1×.
- One measurement group consists of three independent trials of identical source. If repeating on another card, compare medians and use the lower of the two groups for the published protocol. The CLI reports each group separately. `supplemental_groups` record later checks outside selection. The 950PR results for `to.dtype` and `type_as.default` include medians below 1× on some cards.
- Default trial timeouts are 1,200 seconds for MSPTI and 7,200 seconds for Profiler. Use `--timeout` to override them. Profiling a large copy or `aten.neg.default` on 950PR can take many minutes. The batch runner writes an operator receipt only after all its trials finish. Avoid running concurrent jobs on the same device.
- If the candidate fails to compile, first check the compiler, CMake rules, torch-npu headers and target device. If integrity or isolation checks fail, resolve the reported condition before interpreting performance. A generated scaffold requires implementation before evaluation.
