# stochastic-quantization-backends

Scalar CPU, AVX2, and CUDA backends for stochastic quantization, with tests and benchmark tooling.

The backends compress dense FP32 vectors with norm-scaled stochastic quantization. The scalar C, AVX2, and CUDA backends use the same fixed reduction order and random-number mapping, so their compressed records can be compared byte for byte.

This repository contains no benchmark results. Regenerate them with the commands in [Reproduce the benchmark](#reproduce-the-benchmark).

## Project overview

Stochastic quantization replaces FP32 values with compact, randomly rounded codes and reconstructs approximations using a shared scale. Each magnitude is scaled, then rounded to one of its two neighboring integers with a probability determined by its fractional part. In exact arithmetic, reconstruction equals the original value in expectation. Finite-precision and empirical checks are separate questions.

The benchmark driver compares the backends at 4 and 8 bits on three synthetic input families: dense vectors, sparse vectors, and tensors with ResNet-18 shapes. The dense and sparse grids cover 17 power-of-two sizes from 2^10 to 2^26 elements. The [benchmark protocol](docs/benchmark-protocol.md) defines the paths, timing boundaries, and evidence rules.

## Input, process, and output

In the diagrams, red denotes threads, green denotes thread blocks, and blue denotes data.

**Input:** raw little-endian FP32 values, a bit width of 4 or 8, a 64-bit seed, and 32-bit tensor and invocation identifiers. Empty and all-zero vectors use scale zero. Nonfinite values and norms unrepresentable as finite FP32 are rejected. Arbitrary lengths include odd lengths and partial CUDA blocks.

1. **K1, scale:** Compute the L2 norm using max-rescaling and staged parallel reductions. CUDA spreads the work across threads while keeping the logical order of additions used by C. The resulting scale is shared by all elements.
<img width="2205" height="1479" alt="K1 scale computation diagram" src="https://github.com/user-attachments/assets/c6c4bba8-753e-45d2-a77f-93438eaf2474" />

2. **K2, stochastic rounding:** Each thread processes groups of up to four elements. It scales their magnitudes, rounds them stochastically, and restores their signs to produce unsigned codes. Philox4x32-10 assigns random words by seed and logical identifiers, independently of launch geometry. The stage outputs one scaled code per input element.
<img width="1878" height="2127" alt="K2 stochastic rounding diagram" src="https://github.com/user-attachments/assets/5618abaf-295b-4b42-9abc-d8e64e48c308" />

3. **K3, packing:** Each thread writes one payload byte per grid-stride iteration: one code at 8 bits or two at 4 bits. An unpaired final 4-bit code occupies the low nibble, with the high nibble set to zero. The host adds the 20-byte record header.
<img width="3267" height="2091" alt="K3 packing diagram" src="https://github.com/user-attachments/assets/43bac3b5-a3c4-4adb-a7d1-0632027b81ac" />

**Output:** a version-1 `MSQ1` record with a 20-byte header and `ceil(N*bits/8)` payload bytes. Decoding produces FP32 approximations. For nonempty input the byte compression ratio is `4*N / (20 + ceil(N*bits/8))`. Tiny records can exceed input size. The [technical contract](docs/technical-contract.md) defines arithmetic, layout, and rejection rules.

### Design choices and record identity

- **Fixed reduction order.** Floating-point addition is not associative, so K1 uses one pairwise tree over 256-element blocks on every backend. The scale is then identical on CPU and CUDA, and the records can be compared byte for byte.
- **Counter-based random numbers.** Philox derives each four-element group's random words from the seed and identifiers alone. Rounding choices do not depend on thread scheduling or launch geometry.
- **Packing on the GPU.** K3 packs the codes before they leave the device. Copying unpacked codes back would lengthen the transfer that the host-origin path counts.
- **Two CPU baselines.** The multithreaded AVX2 backend is the primary CPU baseline for the CUDA paths. The scalar comparator is single-threaded, unvectorized C and gives a sequential reference point.

## Build, verify, and run

Use PowerShell from the repository root. Install Python 3.11 or newer, `uv`, `just`, Git, and Visual Studio's x64 C++ tools. CUDA execution needs a compatible NVIDIA GPU, driver, and toolkit. The build wrapper locates MSVC without a developer prompt. Record the actual versions of your toolchain. The [reproduction guide](docs/reproduction.md) lists the reference environment.

```powershell
uv sync --group dev
just test-cpu
just verify

# CUDA machine only
$env:CUDA_ARCH = 'native'
just toolchain
just test-rng
just test-cuda
```

`test-cpu` builds the CPU CLI and the native tests, then runs the Python oracle and CLI suite. `test-cuda` builds a CUDA-enabled CLI and runs the CUDA acceptance tests. Both write the same `build\stoquant.exe`, so after a CPU build, rebuild CUDA before using `--backend cuda`.

Generate input, compress at both widths with both required backends, and decode:

```powershell
uv run python -c "import numpy as np; np.random.default_rng(2026).normal(size=1024).astype('<f4').tofile('input.f32')"
just build-cuda
foreach ($bits in 4, 8) {
    foreach ($backend in 'cpu', 'cuda') {
        .\build\stoquant.exe compress --input input.f32 --output "$backend-q$bits.msq" --bits $bits --seed 123 --tensor-id 7 --invocation-id 9 --backend $backend
        .\build\stoquant.exe decompress --input "$backend-q$bits.msq" --output "$backend-q$bits.f32"
    }
    Get-FileHash "cpu-q$bits.msq", "cuda-q$bits.msq" -Algorithm SHA256
}
```

Matching hashes show that the C and CUDA backends produced the same record for this input. The decoded values are approximations of the input, so check them numerically. On a CPU-only machine, use `just build-cpu` and only `'cpu'` in the inner loop.

### Reproduce the benchmark

`just bench-matrix-plain` and `uv run python -m stoquant bench-matrix` run the benchmark driver without the notification setup used by the `just bench-matrix` wrapper. Run the commands from a clean, committed tree. The pilot is not evidence. Review the pilot output and readiness checks before you start a full sweep.

```powershell
just build-cuda
just build-stream-probe
uv run python -m stoquant bench-matrix --pilot
# After reviewing the pilot and satisfying readiness:
uv run python -m stoquant bench-matrix
```

The default command runs the 17-size grid (`2^10` to `2^26` elements) at 4 and 8 bits on the 11 pre-registered paths, 374 cases in total. A standard evidence run uses the default paths, and the study runs each input family (`dense`, `sparse`, `model`) as its own snapshot. Readiness checks cover available memory, competing processes, clean Git state, and GPU clock-event reasons. Pilots and readiness overrides are non-evidence. Preserve manifests, build and source provenance, input hashes, correctness results, raw samples, and `summary.csv` unchanged.

Verification covers prescribed-scale and random-word cases, CPU and CUDA bytes and scales, FP64 reconstruction bounds, and empirical means across seeds. It also checks Philox known-answer vectors, stream mapping, malformed records, nonfinite and overflow rejection, saturation, zero, and odd lengths at both widths.

## Limitations

This measures synthetic-vector compression and reconstruction. It does not measure training accuracy, convergence, network transmission, or federated-learning benefit. Ideal-arithmetic unbiasedness differs from finite-precision and empirical checks. Speedups against the AVX2 baseline do not establish an advantage over every optimized CPU implementation. Resident timings exclude transfers. A run on another machine establishes only the behavior it exercised.
