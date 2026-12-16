# Reproduction path

Status: The CPU 8-bit and 4-bit pipelines, the CUDA 8-bit and 4-bit pipelines, launch-geometry independence, full decoder validation, Layer 3 unbiasedness checks, and the benchmark driver are implemented.

This document describes how to build, test, and reproduce the backends and the benchmark runs.

## What exists

The repository builds the command-line tool `build/stoquant`, as a CPU-only or a CUDA-enabled build, the CUDA RNG check `build/test_rng`, and the CPU-only Philox check `build/test_rng_cpu`.
The CPU tool compresses raw little-endian FP32 vectors into version-1 8-bit or 4-bit records. It decodes each record to raw FP32.
The NumPy oracle independently implements Philox4x32-10 and the CPU quantization path at both 8-bit and 4-bit widths.
The CUDA tool supports 8-bit and 4-bit compression and shares the CPU decoder. `just test-cuda` checks byte parity, prescribed-scale parity, the FP64 reconstruction bound, launch-geometry independence, determinism, invalid inputs, and timing output on a local CUDA device.

## Reference environment

The tables below record the environment used for development and acceptance runs. Record the versions on your own machine when you reproduce a result. `just toolchain` prints the local versions.

| Component | Version |
| --- | --- |
| GPU | NVIDIA GeForce RTX 5060, compute capability 12.0 (`sm_120`), driver 610.88 |
| CUDA toolkit | 13.5 (`nvcc` V13.5.37) |
| C compiler | MSVC `cl` 19.52.37029 for x64 |
| RNG dependency | Random123 v1.14.0, commit `726a093`, vendored in `third_party/random123` |
| CUDA RNG build flags | `-O2 -arch=native -Inative -Ithird_party/random123/include --Werror all-warnings -Xcompiler /W4 -Xcompiler /WX -Xcompiler /wd4068` |
| CUDA quantizer build flags | `-O2 -arch=native -Inative -Ithird_party/random123/include --fmad=false --ftz=false --prec-div=true --prec-sqrt=true --Werror all-warnings -Xcompiler /W4 -Xcompiler /WX -Xcompiler /wd4068` |
| CPU build flags | `/O2 /W4 /WX /std:c11 /fp:precise /Inative /Ithird_party/random123/include` |

`nvcc --list-gpu-arch` includes `compute_120`, and `nvcc` 13.5 accepted MSVC 19.52 without `-allow-unsupported-compiler`.
The `/wd4068` flag silences MSVC warnings about CUDA-only pragmas in the vendored Random123 headers.

## Build and RNG check

Requires `just`, the CUDA toolkit, and an NVIDIA GPU.
On Windows, also install Visual Studio with the x64 C++ tools; `tools/with-msvc.ps1` enters its developer environment, so no developer prompt is needed.

```powershell
just toolchain
$env:CUDA_ARCH = 'sm_120'
just test-rng
$env:CUDA_ARCH = 'native'
just build-rng-cpu-test
.\build\test_rng_cpu.exe
just test-cuda
```

`CUDA_ARCH` defaults to `native`, which targets the GPU in the build machine.
Set it explicitly when recording a result.
`just test-rng` builds `build/test_rng`, prints the detected GPU, and exits nonzero on any failure.
It checks:

- Upstream Philox4x32-10 known-answer vectors on CPU and GPU.
- The seed, group, tensor, and invocation mapping from the technical contract, including 64-bit group splitting.
- Rejection of tensor and invocation identifiers above `2^32-1`.
- Bitwise CPU/GPU agreement for 1,000,003 elements under six block and grid geometries, including the capped automatic grid.
- The Bernoulli threshold at `p=0`, `p=1`, `p=1-2^-24`, and `p=0.5` on CPU and GPU.

`just build-rng-cpu-test` builds `build/test_rng_cpu` without CUDA. Running it checks the Philox known-answer vectors, stream mapping, and identifier overflow rejection on CPU.

`just build-cuda` compiles the C host sources as C and the CUDA kernels with precise FP32 division and square root, flush-to-zero disabled, and fused multiply-add disabled. CUDA quantization accepts 8-bit and 4-bit records. Run `just test-cuda` to build that executable and exercise its acceptance suite.

## CPU pipeline

Requires `just`, Python 3.11 or newer, `uv`, and a C compiler. On Windows, `tools/with-msvc.ps1` enters the x64 MSVC environment.

```powershell
just test-cpu
```

`just test-cpu` builds the native CPU CLI and four C test executables, then runs the NumPy/pytest oracle and CLI suite. The first run resolves NumPy and pytest from the checked-in `pyproject.toml` and `uv.lock`.

The CLI consumes and produces raw little-endian FP32 files. A seeded compression computes the FP32 L2 scale and uses the logical Philox stream:

```powershell
just build-cpu

# 8-bit compression (default) and decompression
build\stoquant.exe compress --input input.f32 --output tensor_q8.msq --bits 8 --seed 123 --tensor-id 7 --invocation-id 9
build\stoquant.exe decompress --input tensor_q8.msq --output reconstructed_q8.f32

# 4-bit compression and decompression
build\stoquant.exe compress --input input.f32 --output tensor_q4.msq --bits 4 --seed 123 --tensor-id 7 --invocation-id 9
build\stoquant.exe decompress --input tensor_q4.msq --output reconstructed_q4.f32
```

For layer-1 checks, pass a prescribed FP32 scale and a raw little-endian uint32 word file containing one word per input element:

```powershell
build\stoquant.exe compress --input input.f32 --output tensor_q8.msq --bits 8 --seed 123 --scale 2.0 --words prescribed-words.u32
build\stoquant.exe compress --input input.f32 --output tensor_q4.msq --bits 4 --seed 123 --scale 2.0 --words prescribed-words.u32
```

The CLI requires `--seed` for every compression command. `--words` supplies the random decisions for prescribed-scale tests. `--bits` accepts `4` or `8` (defaulting to `8`). The exact header layout, 4-bit nibble packing, pairwise FP32 reduction, and layer-2 bounds are in [the technical contract](technical-contract.md).

`--backend cpu-avx2` runs the multithreaded AVX2 CPU compressor, which writes the same bytes as `--backend cpu`; `--threads N` sets its team. `just vec-report` checks that the compiler (MSVC on Windows, gcc on Linux) vectorizes its hot loops.

The CUDA backend is selected with `--backend cuda`; it supports both 8-bit and 4-bit records (`--bits 8|4`). Optional `--block-size` and `--grid-size` configure execution geometry, and `--k1 optimized` selects the optimized scale-stage kernels, which write the same bytes as the default `reference`. Add `--timings` to emit a single JSON line to stderr with K1, K2, K3 device event times and host measured H2D/D2H copy times. For acceptance timing, use an input of `2^22` FP32 elements and record the output line together with the GPU, driver, and toolkit versions from `just toolchain`:

```powershell
# 8-bit CUDA compression with timings
build\stoquant.exe compress --input input-2m22.f32 --output tensor-q8.msq --bits 8 --seed 123 --backend cuda --timings

# 4-bit CUDA compression with timings
build\stoquant.exe compress --input input-2m22.f32 --output tensor-q4.msq --bits 4 --seed 123 --backend cuda --timings
```

The input is generated with NumPy `default_rng(2026).normal(size=2^22).astype(float32)`. A local acceptance run checks that the CUDA and CPU records are byte-identical for the same input and seed. It is not the benchmark matrix.

### Verified test commands

Run the full CPU verification suite or run specific components directly:

1. **Full CPU suite**:
   ```powershell
   just test-cpu
   ```
   Builds `build/stoquant`, `build/test_codec`, `build/test_quantizer`, `build/test_quantizer_avx2`, and `build/test_rng_cpu`, executes the native C test binaries, and runs the pytest test suites.

2. **C unit tests (codec, quantizer, AVX2 quantizer and Philox RNG)**:
   ```powershell
   just build-cpu
   .\build\test_codec.exe
   .\build\test_quantizer.exe
   .\build\test_quantizer_avx2.exe
   .\build\test_rng_cpu.exe
   ```
   - `test_codec.exe` verifies 4-bit and 8-bit header encoding, 4-bit nibble decoding, odd-length records, and every decoder rejection branch (magic mismatch, unsupported version, unsupported bit width, nonzero reserved bytes, nonfinite/negative scale, payload length mismatch, nonzero padding nibble, out-of-range codes, and malformed zero-scale records).
   - `test_quantizer.exe` verifies FP32 L2 norm reduction, 4-bit and 8-bit quantization against prescribed words, signed zero (+0 decode), large magnitudes without intermediate overflow via max-rescaling, saturation boundaries, odd lengths (1, 3, 5, 257), and the 4,096-seed C Layer 3 unbiasedness loop.
   - `test_rng_cpu.exe` verifies Philox known-answer vectors, logical stream mapping, and rejection of tensor and invocation identifiers above `2^32-1` without requiring CUDA.

3. **NumPy oracle tests**:
   ```powershell
   uv run pytest tests/test_oracle.py
   ```
   Verifies Python Philox4x32-10, 4-bit and 8-bit FP32 quantization against prescribed words, FP64 reference bounds, record serialization, and decoder error checking.

4. **CLI, decoder rejection, edge case, and Layer 3 tests**:
   ```powershell
   uv run pytest tests/test_cli.py
   ```
   To run specific subsets:
   ```powershell
   # Decoder rejection suite (all malformed input checks)
   uv run pytest tests/test_cli.py -k test_decompress_rejects

   # FP32 L2 scale overflow test
   uv run pytest tests/test_cli.py -k test_compress_fp32_norm_overflow_rejects

   # Edge cases (signed zero, large magnitudes, saturation, non-multiple & odd lengths)
   uv run pytest tests/test_cli.py -k "test_compress_edge_cases or test_compress_signed_zero"

   # Layer 3 empirical unbiasedness across 4,096 seeds
   uv run pytest tests/test_cli.py -k test_layer3_unbiasedness
   ```

On Linux, `build-rng` and `test-rng` call `nvcc` with the system host compiler.

## Local quality preflight

After changing Python reference, analysis, or tooling code, run `just format` and then `just lint`.
Before declaring a code change ready, run `just verify`, which includes Ruff linting and a formatting check.

## Benchmark matrix and snapshots

The benchmark driver measures in-process throughput with `stoquant bench` for the 11 pre-registered paths (scalar comparator, AVX2, and CUDA, at the resident, host-origin, and GPU-origin boundaries, pageable and pinned) at 4 and 8 bits. By default it runs the size sweep: every power of two from $2^{10}$ to $2^{26}$ elements (17 sizes, 374 cases). Each (size, bits) cell is gated on Layer 2 correctness and CPU/CUDA byte parity before timing. Cells run in a seeded random order after a 20-second GPU warm-up, and every path runs as a separate process in each of 22 trials, in a Williams design of path orders. Each timed process first runs untimed repetitions of its path for about one second (at least 10 repetitions). The driver does not exclude any logical CPU; on Linux it pins the process to the GPU-local NUMA node's CPUs, and on Windows `--affinity-mask` applies the process affinity. Children inherit the mask.

An evidence sweep refuses to start unless the readiness check passes: at least 4 GiB of physical RAM is available, no other `stoquant` process is running, the git tree is clean, and the GPU reports no active clock-event reason other than `GpuIdle`. There is no reboot-age or open-window limit; uptime is recorded as context. Start evidence commands through `just` or `uv run python -m stoquant <command>`; the installed `stoquant` console command runs as a process of that name and so fails the check. `--ignore-readiness` runs anyway and marks the snapshot non-evidence; a dirty tree needs `--allow-dirty` as well. On a laptop, the check also fails when the machine runs on battery, so connect AC power first. An unknown power state passes, and a failed power probe fails the check.

### Running the benchmark matrix

`just bench-matrix` requires the local ntfy settings and sends a preflight notification before it starts the benchmark driver. Copy `.env.example` to `.env` and fill in `NTFY_TOPIC` and `NTFY_TOKEN` to use it. `just bench-matrix-plain` runs the same driver and takes the same arguments without notifications. Notification setup does not change the benchmark protocol or results.

```powershell
# Pilot: four sizes (2^10, 2^14, 2^20, 2^26), both bit widths, into results/pilots/ (never evidence)
just bench-matrix --pilot

# Build the CUDA executable and run the 374-case size sweep (11 paths, 22 trials)
just bench-matrix

# CPU-only subset: scalar comparator and AVX2 paths, pageable only
just bench-matrix --backends cpu cpu-avx2

# Input families (non-dense snapshots get a -<family> suffix)
just bench-matrix --input-family sparse
just bench-matrix --input-family model --model-tensors distinct

# Render F1-F4 and report.md (crossover, T1) into derived/ (dense cases only)
just figures results/<date>-<short_rev>
```

Evidence runs need a clean git tree, and an untracked snapshot under `results/` makes the tree dirty for the next run. Write local runs to `results/runs/<name>` with `--output-dir`. Git ignores `results/runs/`, like `results/pilots/`, so it keeps the tree clean. Finished runs in that folder are not backed up, and `git clean -fdx` deletes them, so copy each finished run elsewhere. Move a run out of `results/runs/` into a dated `results/` folder when the project freezes it.

### Layer 3 empirical expectation suite

`just unbiasedness` builds the CUDA executable and runs the full expectation suite of the technical contract (correctness layer 3): four inputs, both bit widths, both backends, 4,096 seeds, about a minute on the RTX 5060. It writes `results/<date>-<short_rev>-unbiasedness/unbiasedness.json` and `derived/f_unbiasedness.png` and exits nonzero if any case fails. Run it from a clean tree; `--allow-dirty`, `--seeds N`, `--backends cpu`, and `--output-dir DIR` give non-evidence runs.

The shared `build-stream-probe` recipe remains available because matrix provenance and the CUDA test suite use its device attributes.

### Inspecting results and provenance

Snapshots are stored in `results/<local-date>-<short_rev>/`. Writers create `<name>.partial` first and rename it when the run completes. An interrupted run keeps the partial folder for diagnosis; start a new run with a new name. Raw files remain write-once. Figures and reports regenerate in `derived/`.

The matrix run also writes `run-plan.json` for progress notifications. Raw files include:
- `manifest.json`: Run-level provenance including git revision and dirty state, hardware, the verified `build_stamp` and build commands from `just --dry-run build-cuda`, CUDA toolkit, driver, transfer policies (`transfer_policies`, `["pageable"]` by default), the measured `paths` and `trial_design`, GPU state before and after the warm-up and after the run, the case order and its seed, trial orders, the statistics method and claim rule, input hashes, the affinity mask, readiness facts, the memory threshold, power plan and HAGS state, and `evidence` with its `non_evidence_reasons`.
- `summary.csv`: Per-case `boundary`, `transfer_policy`, `path_label`, and `baseline`, pooled median and IQR, `k1_median_ms` and `kernel_median_ms`, trial-median range, the diagnostic `spread_ratio`, `speedup_vs_c` with its range, paired geometric-mean bootstrap CI and verdict, and the `boundary_inversion` and `direction_supported` flags.
- `case_*.json`: Per-trial raw samples (`trial_runs[].samples_ms`, `k1_ms`, `k2_ms`, `k3_ms`, for host-origin `h2d_ms` and `d2h_ms`, for GPU-origin `d2h_ms`, and for CPU GPU-origin `cpu_ms`) with each trial's path order and invocation identifiers, the case's `execution_index`, pooled samples, statistics, `stage_medians_ms`, configuration, and correctness validation results. CUDA runs also record one GPU clock, power and thermal reading per trial in `gpu_state_after_trial`, on the last path run of that trial. The reading is for analysis only and never affects a verdict.
- `msvc_vectorization_report.txt`: MSVC `/Qvec-report:2` diagnostics from recompiling the comparator sources with the exact benchmarked host flags; the command is at the top of the file. Linux runs write `gcc_vectorization_report*.txt` from `-fopt-info-vec` instead.

After a run, view the summary table of the newest snapshot:

```powershell
Get-Content (Get-ChildItem results -Directory | Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName\summary.csv
```

## Restructure equivalence check

`just equivalence` builds the CUDA executable and stream probe, then runs `tools/equivalence.py`, which drives command-line interfaces and imports no project code. Its live runs cover the benchmark matrix, unbiasedness, and fixed compression/decompression records; routine changes use the bounded smoke below.

```powershell
# On the reference commit, with no modified tracked files: write the baseline
just equivalence capture

# On a later commit: exit 0 when equivalent, exit 1 with the differing leaves listed
just equivalence compare
```

`capture` writes `build/equivalence/<sha>.json` under the primary checkout (the parent of the git common directory), so every worktree shares it. It refuses to overwrite an existing baseline and refuses a tree with modified tracked files unless given `--allow-dirty`. `compare` reads the only stored baseline, or the one named by `--baseline` (a file path or a commit prefix in the store), and never writes to the store. Once the store holds several baselines, name one with `--baseline <commit-prefix>`. Both accept `--store DIR`.

The live runs use 22 trials, the smallest count the 11-path Williams design accepts. A baseline captured before that change used 10 trials, so recapture it before the next `compare`. A change that moves a loop or deletes a function shifts the MSVC vectorization-report counts the fingerprint records, so `compare` fails on those leaves alone. After confirming that only those counts differ, record the deviation in the change description, run `just equivalence capture` on the branch head, and check it with `compare --baseline <sha>`.

Each run fingerprints:

- short benchmark-matrix sweeps (dense, sparse, and model families, with GPU-origin paths and both transfer policies), and a small unbiasedness run, with warm-ups shortened and readiness overridden;
- the record bytes and decompressed output of `compress` and `decompress` over fixed inputs, for every backend, both bit widths, two seeds, both K1 variants, and the tensor and invocation identifiers;
- every snapshot under `results/` except `pilots/` and `runs/` (git-ignored local runs): a content hash of each, plus a report re-rendered from it into a scratch folder where the current renderer supports it. Archived K1 experiment snapshots remain content-hashed; they are not regenerated by live K1 research commands.

Measured values are redacted. These include timings, timestamps, and statistics that depend on timing. Subtrees that describe the machine, the tree, or timing-dependent decisions are collapsed, so even their length is ignored: build flags, git provenance, hardware, toolkit and driver, device, GPU state, readiness facts and verdicts, and evidence status and its reasons. Paths are scrubbed. Figures drawn from timings are recorded only as present; the unbiasedness figure is hashed. Redaction rules match key paths from each output file's root, so the output layout is part of the compared behavior. Everything else must match exactly: case lists and order, configuration, correctness results, exit codes, record and file hashes, CSV key columns, and vectorization verdict counts. The run also fails if any file under `results/` changes, except under `runs/`.

After a baseline is established, routine changes may edit only the `INVOCATION` table at the top of the tool, which holds the binary path, the command that starts each script, and the environment-variable prefixes to scrub. Changes to comparison or normalization policy require a reviewed baseline transition: inspect and classify every difference from the old pin, record the new boundary, and capture a golden for the new state.

The current pin is `tests/golden/b569a3516d3fec9b4949249f73114971afa35bc8.json`. Its build-stamp revision and executable hash are normalized because clean rebuilds change them without changing behavior. Tree dirty state and fingerprint, correctness outputs, record and decode hashes, configuration and case order, and vectorization verdicts remain compared. Metadata names are compared exactly.

### Routine change smoke

Build the CUDA binary once, then run the bounded smoke:

```powershell
just build-cuda
just equivalence-smoke
```

`just equivalence-smoke` stops its native commands by 285 seconds, leaving time for cleanup and reporting within a five-minute cap. It runs fixed normal, mixed odd-length, and all-zero inputs at 4 and 8 bits through the scalar CPU, AVX2 CPU, and CUDA reference and optimized K1 paths. Every record must match the scalar CPU record byte for byte, and each record must decode to the same output. The CUDA build stamp is checked before any smoke case runs. Temporary inputs and outputs are removed when the command exits.

This is a selected behavior smoke against implementations in the current tree. It does not compare the whole current tree with a fingerprint from an earlier revision, nor cover snapshot rendering, monitoring, or every benchmark and report output. Run focused tests for the changed modules as usual. Use the full capture/compare workflow when publication output contracts or claim rules change and for the final whole-output audit associated with an evidence pin.

## Scope boundary

The backends do not implement full federated training, network transport, or compatibility with other wire formats.
Host-ready means packed bytes in host memory.
