# Hand-Rolled Quantized Matrix Multiplication Kernels on AVX2

**Target:** x86-64 C/C++ integration, primary target AMD Ryzen 7 PRO 6850U / Zen 3+ with AVX2, FMA, F16C, SSSE3/SSE4.1.
**Formats:** fp16, fp8, int8.
**Constraint:** no large external GEMM/DNN libraries such as oneDNN, MKL-DNN, OpenBLAS, BLIS, etc.
**Goal:** define a practical path for building and validating optimized matmul microkernels that can be linked into C/C++ projects.

---

## 1. Executive summary

The primary target machine is an AMD Ryzen 7 PRO 6850U, a Zen 3+ CPU. Its relevant SIMD features are:

| Feature | Present | Consequence |
|---|---:|---|
| AVX2, 256-bit vectors | yes | Main SIMD width for all kernels. |
| FMA | yes | Use `vfmadd231ps`/`_mm256_fmadd_ps` for fp32 accumulation. |
| F16C | yes | Use `vcvtph2ps`/`vcvtps2ph` for fp16 load/store conversion. |
| SSSE3 + SSE4.1 | yes | Use `vpmaddubsw` + `vpmaddwd` for pre-VNNI int8 dot products. |
| AVX-512 | no | No 512-bit kernels, no extra register file, no mask ops. |
| AVX-VNNI / AVX512-VNNI | no | No `vpdpbusd`; int8 must use older multiply-add sequence. |
| AMX | no | No tile matmul path. |
| AVX512-FP16 | no | No native fp16 arithmetic; fp16 is widened to fp32. |
| BF16 | no | No native bf16 path. |
| FP8 hardware | no | fp8 must be software-decoded/dequantized. |

This means the right design is not a separate, fully independent implementation for every dtype. Instead, build one BLIS-style blocked matmul framework with dtype-specific packing and inner-kernel bodies:

1. **fp32 kernel:** baseline AVX2/FMA outer-product microkernel.
2. **fp16 kernel:** load fp16, widen to fp32 using F16C, accumulate with the same fp32 FMA structure, optionally narrow output.
3. **fp8 kernel:** load fp8, software-decode/dequantize to fp32 inside the kernel, then reuse the same fp32 FMA structure. The primary win is reduced bandwidth/cache pressure, not reduced arithmetic cost.
4. **int8 kernel:** use AVX2/SSE pre-VNNI dot-product idiom: `vpmaddubsw` + `vpmaddwd` + `vpaddd`, with appropriate signed/unsigned quantization and packed layout.

The work should be done as small representative spikes, not by writing a huge library up front. First make the fp32 AVX2 microkernel achieve a credible fraction of peak throughput. Only then add fp16, int8, and fp8.

---

## 2. Hardware implications for this target

### 2.1 Zen 3+ SIMD constraints

The Zen 3+ target has 16 architectural YMM registers in x86-64 AVX2 mode. That is a major constraint for microkernel shape. An AVX2 `__m256` holds:

- 8 × fp32
- 16 × fp16 as raw storage, but fp16 arithmetic is unavailable
- 32 × int8
- 8 × int32

For floating-point GEMM, a single `__m256` accumulator represents 8 fp32 output elements. Because only 16 YMM registers are available, the microkernel cannot keep a huge output tile in registers. Some registers must be reserved for A broadcasts, B vector loads, conversion temporaries, and loop state.

A practical fp32/fp16/fp8 starting point is:

- `MR = 4` rows
- `NR = 16` columns
- 4 rows × 16 columns = 64 scalar C elements
- 64 / 8 = 8 YMM accumulators

This leaves roughly 8 registers for B vectors, A broadcasts, decode/conversion temporaries, and address calculations. Other plausible shapes are `MR=8, NR=8` or `MR=6, NR=16`, but `4x16` is a conservative first spike.

### 2.2 Peak arithmetic versus actual bottlenecks

For fp32, Zen 3-class cores can issue two 256-bit FMA operations per cycle under ideal conditions. Each 256-bit fp32 FMA computes 8 multiply-adds, or 16 FLOPs if using the common GEMM FLOP convention. Ideal per-core fp32 peak is therefore approximately:

```text
2 FMA/cycle × 8 lanes × 2 FLOPs/FMA × frequency
= 32 FLOPs/cycle × frequency
```

In practice, hand-written kernels are limited by:

- register pressure;
- instruction scheduling;
- load bandwidth;
- L1/L2 miss behavior;
- packing overhead;
- edge/tail handling;
- thread scheduling and C write-back bandwidth.

The low-precision formats do not magically increase fp32 FMA throughput on this machine:

- fp16 still widens to fp32 before arithmetic;
- fp8 still decodes to fp32 before arithmetic;
- int8 gets more integer multiply density, but lacks VNNI, so the dot product costs multiple instructions.

The expected win for fp16/fp8 is primarily cache and memory bandwidth. The expected win for int8 is both bandwidth and denser integer dot-product instructions, but only if packing is done correctly.

---

## 3. Overall GEMM architecture

Use a BLIS-like decomposition:

```text
C[M,N] += A[M,K] × B[K,N]
```

Break the problem into three levels:

1. **Macro blocking:** choose cache-sized panels of A and B.
2. **Packing:** copy panels into contiguous, kernel-friendly layouts.
3. **Microkernel:** compute one small `MR × NR` C tile entirely in registers.

A typical loop nest is:

```c
for (jc = 0; jc < N; jc += NC) {          // B/C column block
  for (pc = 0; pc < K; pc += KC) {        // K block
    pack_B(B[pc:pc+KC, jc:jc+NC]);

    for (ic = 0; ic < M; ic += MC) {      // A/C row block
      pack_A(A[ic:ic+MC, pc:pc+KC]);

      for (jr = 0; jr < NC; jr += NR) {
        for (ir = 0; ir < MC; ir += MR) {
          microkernel(MR, NR, KC,
                      packed_A + ir*KC,
                      packed_B + jr*KC,
                      C + (ic+ir)*ldc + (jc+jr), ldc);
        }
      }
    }
  }
}
```

The important rule is that the microkernel should see simple, predictable, contiguous memory accesses. Strided and irregular input layouts should be handled during packing, not in the inner loop.

### 3.1 Why packing is mandatory

A naive matmul inner loop repeatedly walks either A or B with poor locality. An optimized microkernel wants:

- B loaded as full contiguous YMM vectors;
- A values broadcast cheaply;
- no cache-line bouncing;
- no TLB-unfriendly strides;
- K unrolled by a small factor;
- no conditionals inside the hot K loop;
- predictable alignment.

Packing converts arbitrary row-major/column-major user matrices into a layout that the kernel can consume at maximum throughput. This has a cost, but the cost is amortized when each packed panel is reused across many output tiles.

For small matrices, packing may dominate. In that case, provide a small-matrix direct path later. Do not optimize that first.

---

## 4. Floating-point microkernel family

The fp32, fp16, and fp8 kernels should share one conceptual structure:

```text
load/decode A scalar(s)
load/decode B vector(s)
accumulate C registers with fp32 FMA
store/narrow C
```

The differences are entirely in `load/decode` and `store/narrow`.

### 4.1 fp32 kernel

The fp32 kernel is the baseline. For `MR=4, NR=16`, keep eight accumulators:

```c
__m256 c00, c01;  // row 0, cols 0..7 and 8..15
__m256 c10, c11;  // row 1
__m256 c20, c21;  // row 2
__m256 c30, c31;  // row 3
```

For each K step:

```c
__m256 b0 = _mm256_load_ps(&Bpack[k * NR + 0]);
__m256 b1 = _mm256_load_ps(&Bpack[k * NR + 8]);

__m256 a0 = _mm256_broadcast_ss(&Apack[0 * KC + k]);
__m256 a1 = _mm256_broadcast_ss(&Apack[1 * KC + k]);
__m256 a2 = _mm256_broadcast_ss(&Apack[2 * KC + k]);
__m256 a3 = _mm256_broadcast_ss(&Apack[3 * KC + k]);

c00 = _mm256_fmadd_ps(a0, b0, c00);
c01 = _mm256_fmadd_ps(a0, b1, c01);
c10 = _mm256_fmadd_ps(a1, b0, c10);
c11 = _mm256_fmadd_ps(a1, b1, c11);
c20 = _mm256_fmadd_ps(a2, b0, c20);
c21 = _mm256_fmadd_ps(a2, b1, c21);
c30 = _mm256_fmadd_ps(a3, b0, c30);
c31 = _mm256_fmadd_ps(a3, b1, c31);
```

Unroll K by 2, 4, or 8 after the scalar version is correct. The scheduler needs enough independent FMAs to cover latency. Eight accumulators is enough to begin with; benchmark before increasing tile size.

### 4.2 fp16 kernel

The machine has F16C but no native fp16 arithmetic. Therefore fp16 is a storage format only:

```text
fp16 input -> widen to fp32 -> fp32 FMA accumulation -> optional fp16 output
```

For B, a packed row of 16 fp16 values can be loaded as two 128-bit chunks and widened:

```c
__m128i b_half0 = _mm_load_si128((const __m128i*)&Bpack[k * NR + 0]);
__m128i b_half1 = _mm_load_si128((const __m128i*)&Bpack[k * NR + 8]);

__m256 b0 = _mm256_cvtph_ps(b_half0);
__m256 b1 = _mm256_cvtph_ps(b_half1);
```

For A, each scalar fp16 can be loaded and widened. Depending on packing, there are several options:

1. load one fp16 scalar, scalar-convert, broadcast;
2. load 4 or 8 fp16 A values, widen, then shuffle/broadcast;
3. pack A in a layout that lets multiple row values be converted together.

The simplest correct spike can use scalar conversion for A and vector conversion for B. If conversion becomes measurable, improve A packing.

The expected performance profile:

- compute-bound small K: fp16 may be similar to or slightly slower than fp32 because of conversion overhead;
- cache/bandwidth-bound large K: fp16 should beat fp32 because A and B are half the size;
- output in fp32 is easiest and most accurate;
- output in fp16 adds `vcvtps2ph` and precision loss.

Recommended API modes:

```c
matmul_f16f16_f32(...);  // fp16 A/B, fp32 C accumulation/output
matmul_f16f16_f16(...);  // fp16 A/B, fp32 accumulation, fp16 output
```

Avoid fp16 accumulation on this CPU. It is neither fast nor numerically attractive.

### 4.3 fp8 kernel

There is no fp8 hardware support. fp8 must be decoded in software. The target formats should be explicit, e.g.:

- E4M3FN, often used for inference weights/activations;
- E5M2, wider range but less mantissa precision;
- signed/unsigned or finite-only variants;
- per-tensor, per-row, per-column, or per-block scale factors.

The kernel should not treat "fp8" as one universal binary format.

#### 4.3.1 Dequantization strategy

The naive implementation is:

```text
fp8 matrix -> temporary fp32 matrix -> fp32 matmul
```

This is easy but destroys much of the fp8 bandwidth advantage because the temporary fp32 panel is 4× larger than the source fp8 panel.

The better implementation is:

```text
load fp8 from packed panel
software-decode to fp32 registers
apply scale
FMA directly into fp32 C accumulators
never materialize decoded fp32 panel
```

For E4M3-like fp8 to fp16, a known bit-hack is:

```text
magnitude = (byte & 0x7f) << 7
interpret magnitude as fp16-ish bits
multiply by 256.0 to adjust exponent bias
restore sign bit
```

The intuition:

- E4M3 has exponent bias 7.
- fp16 has exponent bias 15.
- The exponent-bias difference is 8.
- Multiplying by `2^8 = 256.0` corrects the bias for both normal and subnormal values when the bits are positioned appropriately.

For this CPU, the final compute is fp32. A practical sequence is therefore:

1. load 16 or 32 fp8 bytes;
2. expand to fp16-shaped 16-bit lanes using AVX2 integer ops;
3. use F16C `vcvtph2ps` to produce fp32 vectors;
4. multiply by scale factors;
5. run the same fp32 FMA microkernel.

A 256-entry lookup table is also possible because fp8 has only 256 bit patterns. However, an AVX2 full-byte LUT is awkward: `vpshufb` only indexes 16-byte tables per 128-bit lane, so a 256-entry table requires multiple shuffles and blends or gathered loads. The shift/multiply path is usually more attractive for hot kernels.

#### 4.3.2 Scaling

Most practical fp8 matmuls are not just raw fp8 values. They include scale factors:

```text
real_A = scale_A[group] * decode_fp8(A_byte)
real_B = scale_B[group] * decode_fp8(B_byte)
```

Scaling can be:

- per tensor;
- per row;
- per column;
- per K block;
- per 16/32/64-element group.

This choice has major performance implications. Per-tensor scaling is cheap. Per-block scaling is often a good compromise. Per-element scaling is usually too expensive.

For the initial implementation, choose one mode only, for example:

```text
fp8 E4M3 inputs, per-row scale for A, per-column or per-block scale for B, fp32 output
```

Then design the packed layout so the required scales are loaded once per K group or C tile, not for every scalar multiply.

#### 4.3.3 fp8 edge behavior

Decide and document behavior for:

- signed zero;
- NaN encodings;
- infinities if the format has them;
- E4M3 finite-only variants;
- saturation on output quantization;
- denormals/subnormals.

Inference kernels often only need deterministic decode compatible with the quantizer, not IEEE-perfect fp8 behavior. But the scalar reference must match the SIMD kernel exactly.

---

## 5. int8 kernel family

### 5.1 The absence of VNNI

Modern int8 GEMM on newer CPUs often uses VNNI:

```text
vpdpbusd: int32_acc += dot4(uint8, int8)
```

This target does not have VNNI. Therefore the kernel must use the classic pre-VNNI sequence:

```text
vpmaddubsw  // unsigned int8 × signed int8 -> int16 pair sums, saturating
vpmaddwd    // int16 × int16 -> int32 pair sums
vpaddd      // accumulate int32
```

Conceptually:

```text
int32_acc += a0*b0 + a1*b1 + a2*b2 + a3*b3
```

But the hardware computes it in two horizontal reduction stages.

### 5.2 Signedness constraint

`vpmaddubsw` multiplies unsigned bytes by signed bytes:

```text
uint8 × int8 -> int16 pair sums
```

It does not directly implement signed int8 × signed int8. Common choices:

1. **Activations uint8, weights int8.** This matches `vpmaddubsw` naturally.
2. **Signed int8 inputs adjusted to unsigned.** Add 128 to one operand and correct in the epilogue.
3. **Symmetric quantization only for one operand.** Arrange quantization so one side is naturally unsigned.

For example, if A is transformed as:

```text
A_u8 = A_s8 + 128
```

then:

```text
A_s8 * B_s8 = A_u8 * B_s8 - 128 * B_s8
```

The correction term depends on the sum of B over K. If B is packed, precompute this sum during packing and apply it in the epilogue.

For general affine quantization:

```text
real_A = scale_A * (A_q - zp_A)
real_B = scale_B * (B_q - zp_B)
```

The int32 dot before scaling is:

```text
sum_k (A_q[k] - zp_A) * (B_q[k] - zp_B)
= sum_k A_q[k]*B_q[k]
  - zp_A * sum_k B_q[k]
  - zp_B * sum_k A_q[k]
  + K * zp_A * zp_B
```

These row/column sums should be computed during packing, not inside the microkernel.

### 5.3 Saturation caveat

`vpmaddubsw` produces signed 16-bit pair sums with saturation. This can be dangerous if the pair sum exceeds int16 range. For uint8 × int8 worst-case:

```text
255 * 127 + 255 * 127 = 64770
```

which exceeds int16. In practical quantized inference, values are often centered and ranges are smaller, but relying on this blindly is unsafe.

Mitigations:

- use quantization ranges that avoid saturation;
- use narrower effective ranges, e.g. int7 weights;
- test for saturation against a scalar reference;
- consider alternate unpack-to-int16 multiply paths if exact full-range int8×int8 is mandatory, accepting lower performance.

This caveat is one reason VNNI is much better: it performs the 4-byte dot directly into int32 without the intermediate int16 saturation hazard.

### 5.4 int8 packed layout

The int8 kernel should pack data in K groups of 4 or 32 so that the horizontal reductions correspond to the intended dot-product elements.

A conceptual B packing layout for `NR=16` might be:

```text
for k_block in 0..KC step 4:
  for n in 0..NR:
    store B[k_block + 0, n]
    store B[k_block + 1, n]
    store B[k_block + 2, n]
    store B[k_block + 3, n]
```

A must be packed or broadcasted in a compatible way. The exact layout should be designed around the chosen microkernel, not separately.

The central rule is: avoid byte shuffles in the hot loop. Pay for reordering once during packing.

### 5.5 int8 epilogue

The int8 microkernel naturally accumulates int32. The epilogue can then perform one of several outputs:

1. **int32 output:** useful for validation and some downstream accumulators.
2. **fp32 output:** multiply by `scale_A * scale_B`, add bias, store fp32.
3. **int8 output:** requantize with scale, zero point, rounding, clamp to int8/uint8.

The first implementation should support int32 and fp32 output. Requantized int8 output adds complexity and should come later.

---

## 6. Blocking parameters

Initial conservative parameters for this machine:

```text
MR = 4
NR = 16
KC = 128 or 256 for fp32
KC = 256 or 512 for fp16/fp8
MC = chosen so A panel fits L2
NC = chosen so B panel has good L3 reuse
```

These must be benchmarked. A reasonable first heuristic:

- fp32 B panel: `KC × NC × 4` bytes;
- fp16 B panel: `KC × NC × 2` bytes;
- fp8 B panel: `KC × NC × 1` byte;
- int8 B panel: `KC × NC × 1` byte plus packing overhead and sums.

For a 512 KB L2, keep the active A panel, B micro-panel, and C tile comfortably below L2. Do not attempt to fill the entire L2; leave space for other data and hardware prefetch behavior.

Example fp32 sizing:

```text
KC = 256
NR = 16
B micro-panel = 256 × 16 × 4 = 16 KB
A micro-panel for MR=4 = 4 × 256 × 4 = 4 KB
C tile = 4 × 16 × 4 = 256 B
```

This fits easily in L1/L2. Macro panels can be larger and tuned later.

---

## 7. Threading model

The first correct implementation should be single-threaded. After the microkernel and packing are validated, add threading.

Recommended threading:

- parallelize over outer M and/or N blocks;
- each thread owns distinct C tiles;
- B panels should be shared read-only when possible;
- A panels can be packed per thread;
- avoid false sharing on C rows;
- use static scheduling for large uniform matrices.

For this 8-core / 16-thread machine:

- start with 8 threads, one per physical core;
- compare against 16 threads;
- do not assume SMT helps GEMM. Compute-bound kernels may gain little from SMT; memory-bound fp8/fp16 kernels might behave differently.

OpenMP is acceptable if the integration target allows it. Otherwise use a small pthread/thread-pool abstraction. The C API should allow the caller to set thread count explicitly.

---

## 8. C/C++ integration plan

Expose a small C ABI and keep C++ wrappers optional.

### 8.1 Public header

Example:

```c
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum matmul_status {
  MATMUL_OK = 0,
  MATMUL_BAD_DTYPE = 1,
  MATMUL_BAD_SHAPE = 2,
  MATMUL_UNSUPPORTED_CPU = 3
} matmul_status;

typedef enum matmul_fp8_format {
  MATMUL_FP8_E4M3FN = 0,
  MATMUL_FP8_E5M2 = 1
} matmul_fp8_format;

typedef struct matmul_ctx matmul_ctx;

matmul_ctx* matmul_create(void);
void matmul_destroy(matmul_ctx* ctx);
void matmul_set_threads(matmul_ctx* ctx, int threads);

matmul_status matmul_f32(
    matmul_ctx* ctx,
    size_t M, size_t N, size_t K,
    const float* A, size_t lda,
    const float* B, size_t ldb,
    float* C, size_t ldc);

matmul_status matmul_f16_f32out(
    matmul_ctx* ctx,
    size_t M, size_t N, size_t K,
    const uint16_t* A, size_t lda,
    const uint16_t* B, size_t ldb,
    float* C, size_t ldc);

matmul_status matmul_fp8_f32out(
    matmul_ctx* ctx,
    matmul_fp8_format fmt,
    size_t M, size_t N, size_t K,
    const uint8_t* A, size_t lda,
    const uint8_t* B, size_t ldb,
    const float* scale_A,
    const float* scale_B,
    float* C, size_t ldc);

matmul_status matmul_i8_i32out(
    matmul_ctx* ctx,
    size_t M, size_t N, size_t K,
    const int8_t* A, size_t lda,
    const int8_t* B, size_t ldb,
    int32_t* C, size_t ldc);

#ifdef __cplusplus
}
#endif
```

Keep layout assumptions explicit. If only row-major is supported initially, say so.

### 8.2 Source layout

Suggested structure:

```text
matmul/
  include/
    matmul.h
  src/
    matmul.c                 # public dispatch, context, threading
    cpu_features.c           # CPUID checks
    pack_f32.c
    pack_f16.c
    pack_fp8.c
    pack_i8.c
    kernels_avx2_f32.c
    kernels_avx2_f16.c
    kernels_avx2_fp8.c
    kernels_avx2_i8.c
    reference.c              # scalar reference kernels for tests
  tests/
    test_correctness.c
    test_edge_cases.c
  bench/
    bench_gemm.c
  CMakeLists.txt or Makefile
```

### 8.3 Build flags

Compile AVX2 kernel translation units with target-specific flags:

```text
-O3 -mavx2 -mfma -mf16c -mssse3 -msse4.1 -fno-math-errno -fno-trapping-math
```

Optionally for floating-point-only TUs:

```text
-ffast-math
```

But avoid applying `-ffast-math` globally if exact fp8 decode, NaN behavior, or reference comparisons matter.

Runtime dispatch should check CPUID before calling AVX2 kernels. Provide a scalar fallback or fail cleanly with `MATMUL_UNSUPPORTED_CPU`.

---

## 9. Validation plan

Every SIMD kernel needs a scalar reference path. The reference path should be simple, obviously correct, and not optimized.

### 9.1 Correctness tests

Test shapes:

- tiny: 1×1×1, 1×N×K, M×1×K;
- edge: dimensions not divisible by MR, NR, KC;
- square: 16, 32, 64, 128, 257;
- rectangular: tall-skinny and short-wide;
- large: 1024+.

Test data:

- zeros;
- ones;
- random uniform;
- random normal-like;
- extreme fp16/fp8 values;
- int8 min/max;
- quantization zero points;
- K values that stress accumulator range.

### 9.2 Tolerances

fp32 reference versus fp32 kernel:

- relative/absolute tolerance based on operation order;
- do not expect bitwise equality if FMA changes rounding.

fp16/fp8 input with fp32 accumulation:

- reference should decode inputs exactly the same way as the SIMD kernel;
- compare fp32 C with reasonable tolerance;
- for fp8, use format-specific scalar decode.

int8:

- int32 output should be exact if no `vpmaddubsw` saturation occurs;
- include tests designed to detect saturation;
- compare epilogue quantized output against a scalar requantization path.

---

## 10. Benchmark plan and kill criteria

Do not build the full library before measuring the core kernels. Use staged spikes.

### 10.1 Spike 1: fp32 AVX2 microkernel

Implement:

- `MR=4, NR=16` AVX2/FMA microkernel;
- simple packing for A and B;
- single-thread benchmark;
- scalar reference check.

Benchmark shapes:

```text
M=N=K=256
M=N=K=512
M=N=K=1024
M=256,N=2048,K=1024
M=2048,N=256,K=1024
```

Metric:

```text
GFLOP/s = 2*M*N*K / seconds / 1e9
```

Target:

- at least ~40% of plausible single-core peak to continue;
- ~60%+ means the approach is healthy.

If below 40%, fix blocking, packing, and register scheduling before adding other dtypes.

### 10.2 Spike 2: fp16 input, fp32 output

Reuse the fp32 kernel structure, replace loads with F16C conversion.

Measure:

- same shapes as fp32;
- larger K and N to expose bandwidth/cache benefits.

Expected:

- maybe similar to fp32 for small matrices;
- faster than fp32 once memory/cache pressure dominates.

Kill criterion:

- if fp16 never beats fp32 on bandwidth-sensitive sizes, conversion or packing is wrong.

### 10.3 Spike 3: int8 to int32/fp32

Implement:

- int8 packing;
- `vpmaddubsw` + `vpmaddwd` microkernel;
- int32 output first;
- affine quantization epilogue later.

Metric:

- report integer operations per second as `2*M*N*K` for comparison;
- also report wall time versus fp32/fp16.

Expected:

- should beat fp32 in throughput for large matrices;
- should be clearly more bandwidth-efficient;
- if using full-range random int8 and saturation occurs, exactness tests will fail.

Kill criterion:

- less than ~1.2× fp32 on large int8-friendly shapes indicates packing/layout problems.

### 10.4 Spike 4: fp8 to fp32

Implement:

- one fp8 format first, preferably E4M3FN;
- one scale mode first, e.g. per-tensor or per-block;
- in-kernel decode to fp32;
- fp32 output.

Expected:

- faster than fp16 only when bandwidth/cache dominates;
- decode overhead may dominate small matrices;
- the main value appears at large K or when model weights are reused from cache.

Kill criterion:

- if fp8 is slower than fp16 on large bandwidth-bound shapes, decode is too expensive or the packed layout is poor.

---

## 11. Common implementation traps

### 11.1 Optimizing tails too early

Do not pollute the hot microkernel with general tail logic. Use separate cleanup kernels for:

- `M % MR`;
- `N % NR`;
- `K % unroll`.

The main kernel should assume full tiles.

### 11.2 Letting the compiler invent the microkernel

Intrinsics are usually enough, but inspect assembly. Confirm:

- `vfmadd231ps` or equivalent FMA is emitted;
- no unexpected spills in the K loop;
- no scalar loads in B vector paths;
- no redundant conversions;
- address arithmetic is not excessive;
- loop unrolling is as intended.

Use `objdump -d`, `llvm-objdump`, or Compiler Explorer-style inspection.

### 11.3 Ignoring alignment

Use aligned packed buffers, preferably 32-byte aligned for AVX2:

```c
posix_memalign(&ptr, 32, bytes);
```

Use `_mm256_load_ps` for known-aligned packed panels. Use unaligned loads only for user input or tail paths.

### 11.4 Over-threading

More threads are not always faster. Benchmark 1, 2, 4, 8, and 16 threads. Pinning may matter. SMT may hurt if the kernel is already saturating execution ports.

### 11.5 Benchmarking cold starts

Separate:

- packing time;
- kernel time;
- total GEMM time;
- one-shot latency;
- repeated steady-state throughput.

All are useful, but they answer different questions.

---

## 12. Recommended first milestone

Build only this first:

1. C header with `matmul_f32`.
2. Scalar reference f32 matmul.
3. AVX2 `MR=4, NR=16` f32 microkernel.
4. Basic A/B packing.
5. Correctness tests.
6. Single-thread benchmark.

Do not start fp16, fp8, or int8 until the f32 kernel is credible. The f32 kernel validates:

- blocking structure;
- packing API;
- C tile write-back;
- benchmark harness;
- CPUID dispatch;
- build system;
- test infrastructure.

Once that foundation exists, fp16 and fp8 are mostly alternative decode paths, and int8 is a separate inner body using the same blocking discipline.

---

## 13. Bottom line

For this Zen 3+ AVX2 target, optimized low-precision matmul should be approached as follows:

- **fp16:** storage compression only; widen with F16C and accumulate in fp32.
- **fp8:** software decode/dequantize in the hot loop; accumulate in fp32; expect bandwidth wins, not magic arithmetic throughput.
- **int8:** use the pre-VNNI `vpmaddubsw` + `vpmaddwd` pattern with careful signed/unsigned quantization and packing.
- **all formats:** share one blocked GEMM framework, one benchmark harness, one scalar reference suite, and one C ABI.

The hard part is not writing an intrinsic or two. The hard part is choosing a tile shape that fits 16 YMM registers, packing the data so the kernel sees contiguous streams, validating quantization edge cases, and measuring after every small step.
