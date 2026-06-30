#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(NEMOTRON_NATIVE_HAVE_CBLAS)
#include <cblas.h>
#endif

#if defined(NEMOTRON_NATIVE_HAVE_OPENBLAS)
extern "C" void openblas_set_num_threads(int num_threads);
#endif

namespace {

struct Shape {
    const char* name;
    int m;
    int n;
    int k;
};

struct BenchStats {
    double mean_ms = 0.0;
    double min_ms = std::numeric_limits<double>::infinity();
    double max_ms = 0.0;
    std::vector<double> samples_ms;
};

std::string read_first_line(const std::string& path) {
    std::ifstream in(path);
    std::string line;
    std::getline(in, line);
    return line;
}

long rss_kib(const char* key) {
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind(key, 0) != 0) continue;
        std::istringstream iss(line.substr(std::strlen(key)));
        long value = -1;
        iss >> value;
        return value;
    }
    return -1;
}

std::string power_source() {
    const std::vector<std::string> candidates = {
        "/sys/class/power_supply/AC/online",
        "/sys/class/power_supply/ACAD/online",
        "/sys/class/power_supply/ADP1/online",
    };
    for (const auto& path : candidates) {
        const auto line = read_first_line(path);
        if (line == "1") return "AC";
        if (line == "0") return "battery";
    }
    return "battery-or-unknown";
}

bool cpu_has_flag(const std::string& flag) {
    std::ifstream in("/proc/cpuinfo");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("flags", 0) == 0 && line.find(flag) != std::string::npos) return true;
    }
    return false;
}

BenchStats summarize(std::vector<double> samples) {
    BenchStats stats;
    stats.samples_ms = std::move(samples);
    if (stats.samples_ms.empty()) return stats;
    double total = 0.0;
    for (const double value : stats.samples_ms) {
        total += value;
        stats.min_ms = std::min(stats.min_ms, value);
        stats.max_ms = std::max(stats.max_ms, value);
    }
    stats.mean_ms = total / static_cast<double>(stats.samples_ms.size());
    return stats;
}

void fill_inputs(std::vector<std::uint8_t>& a, std::vector<std::int8_t>& b, int m, int n, int k) {
    std::mt19937 rng(0x4e454d4fU + static_cast<unsigned>(m * 131 + n * 17 + k));
    std::uniform_int_distribution<int> adist(0, 15);
    std::uniform_int_distribution<int> bdist(-8, 7);
    for (auto& x : a) x = static_cast<std::uint8_t>(adist(rng));
    for (auto& x : b) x = static_cast<std::int8_t>(bdist(rng));
}

void fill_quant_inputs(
    std::vector<std::uint8_t>& a,
    std::vector<std::int8_t>& b,
    int m,
    int n,
    int k,
    int a_min,
    int a_max,
    int b_min,
    int b_max,
    unsigned seed) {
    std::mt19937 rng(seed + static_cast<unsigned>(m * 131 + n * 17 + k));
    std::uniform_int_distribution<int> adist(a_min, a_max);
    std::uniform_int_distribution<int> bdist(b_min, b_max);
    for (auto& x : a) x = static_cast<std::uint8_t>(adist(rng));
    for (auto& x : b) x = static_cast<std::int8_t>(bdist(rng));
}

void pack_b_pair16(const std::int8_t* b, int n, int k, std::vector<std::int8_t>& packed) {
    if (n % 16 != 0) throw std::runtime_error("this spike expects N multiple of 16");
    const int n_blocks = n / 16;
    const int k_pairs = (k + 1) / 2;
    packed.assign(static_cast<std::size_t>(n_blocks) * k_pairs * 32, 0);
    for (int nb = 0; nb < n_blocks; ++nb) {
        auto* dst_block = packed.data() + static_cast<std::size_t>(nb) * k_pairs * 32;
        const int col0 = nb * 16;
        for (int kp = 0; kp < k_pairs; ++kp) {
            const int k0 = kp * 2;
            const int k1 = k0 + 1;
            auto* dst = dst_block + static_cast<std::size_t>(kp) * 32;
            for (int c = 0; c < 16; ++c) {
                dst[c * 2 + 0] = b[static_cast<std::size_t>(k0) * n + col0 + c];
                dst[c * 2 + 1] = (k1 < k) ? b[static_cast<std::size_t>(k1) * n + col0 + c] : 0;
            }
        }
    }
}

void reference_u8s8_i32(const std::uint8_t* a, const std::int8_t* b, int m, int n, int k, std::int32_t* c) {
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            std::int32_t sum = 0;
            for (int kk = 0; kk < k; ++kk) {
                sum += static_cast<std::int32_t>(a[static_cast<std::size_t>(row) * k + kk])
                    * static_cast<std::int32_t>(b[static_cast<std::size_t>(kk) * n + col]);
            }
            c[static_cast<std::size_t>(row) * n + col] = sum;
        }
    }
}

void kernel_blocks_u8s8_i32(
    const std::uint8_t* a,
    const std::int8_t* packed_b,
    int m,
    int n,
    int k,
    int nb_begin,
    int nb_end,
    std::int32_t* c) {
    const int n_blocks = n / 16;
    const int k_pairs = (k + 1) / 2;
    (void)n_blocks;
    const __m256i zero = _mm256_setzero_si256();
    for (int nb = nb_begin; nb < nb_end; ++nb) {
        const auto* b_block = packed_b + static_cast<std::size_t>(nb) * k_pairs * 32;
        for (int row = 0; row < m; ++row) {
            __m256i acc_lo = zero;
            __m256i acc_hi = zero;
            const auto* a_row = a + static_cast<std::size_t>(row) * k;
            for (int kp = 0; kp < k_pairs; ++kp) {
                const int kk = kp * 2;
                const auto a0 = static_cast<unsigned>(a_row[kk]);
                const auto a1 = (kk + 1 < k) ? static_cast<unsigned>(a_row[kk + 1]) : 0U;
                const __m256i avec = _mm256_set1_epi16(static_cast<short>((a1 << 8U) | a0));
                const __m256i bvec = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_block + static_cast<std::size_t>(kp) * 32));
                const __m256i prod16 = _mm256_maddubs_epi16(avec, bvec);
                const __m128i lo16 = _mm256_castsi256_si128(prod16);
                const __m128i hi16 = _mm256_extracti128_si256(prod16, 1);
                acc_lo = _mm256_add_epi32(acc_lo, _mm256_cvtepi16_epi32(lo16));
                acc_hi = _mm256_add_epi32(acc_hi, _mm256_cvtepi16_epi32(hi16));
            }
            auto* out = c + static_cast<std::size_t>(row) * n + nb * 16;
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 0), acc_lo);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(out + 8), acc_hi);
        }
    }
}

void matmul_u8s8_i32_avx2(
    const std::uint8_t* a,
    const std::int8_t* packed_b,
    int m,
    int n,
    int k,
    std::int32_t* c,
    int threads) {
    if (n % 16 != 0) throw std::runtime_error("N must be multiple of 16");
    const int n_blocks = n / 16;
    threads = std::max(1, std::min(threads, n_blocks));
    if (threads == 1) {
        kernel_blocks_u8s8_i32(a, packed_b, m, n, k, 0, n_blocks, c);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(static_cast<std::size_t>(threads));
    for (int t = 0; t < threads; ++t) {
        const int begin = (n_blocks * t) / threads;
        const int end = (n_blocks * (t + 1)) / threads;
        workers.emplace_back([=]() { kernel_blocks_u8s8_i32(a, packed_b, m, n, k, begin, end, c); });
    }
    for (auto& worker : workers) worker.join();
}

BenchStats bench_int8(
    const std::uint8_t* a,
    const std::int8_t* packed_b,
    int m,
    int n,
    int k,
    std::int32_t* c,
    int threads,
    int warmup,
    int iterations) {
    for (int i = 0; i < warmup; ++i) matmul_u8s8_i32_avx2(a, packed_b, m, n, k, c, threads);
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(iterations));
    for (int i = 0; i < iterations; ++i) {
        const auto start = std::chrono::steady_clock::now();
        matmul_u8s8_i32_avx2(a, packed_b, m, n, k, c, threads);
        const auto end = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(end - start).count());
    }
    return summarize(std::move(samples));
}

void column_sums(const std::int8_t* b, int n, int k, std::vector<std::int32_t>& sums) {
    sums.assign(static_cast<std::size_t>(n), 0);
    for (int kk = 0; kk < k; ++kk) {
        for (int col = 0; col < n; ++col) {
            sums[col] += static_cast<std::int32_t>(b[static_cast<std::size_t>(kk) * n + col]);
        }
    }
}

void make_scales_and_bias(int n, std::vector<float>& scales, std::vector<float>& bias) {
    scales.resize(static_cast<std::size_t>(n));
    bias.resize(static_cast<std::size_t>(n));
    for (int col = 0; col < n; ++col) {
        scales[col] = 0.0007F + 0.00001F * static_cast<float>(col % 17);
        bias[col] = -0.125F + 0.001F * static_cast<float>(col % 251);
    }
}

void affine_epilogue_u8s8_to_f32(
    const std::int32_t* raw,
    const std::int32_t* b_col_sums,
    const float* scales,
    const float* bias,
    int zp_a,
    int m,
    int n,
    float* out) {
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            const auto idx = static_cast<std::size_t>(row) * n + col;
            const std::int32_t centered = raw[idx] - static_cast<std::int32_t>(zp_a) * b_col_sums[col];
            out[idx] = static_cast<float>(centered) * scales[col] + bias[col];
        }
    }
}

void reference_affine_u8s8_f32(
    const std::uint8_t* a,
    const std::int8_t* b,
    const float* scales,
    const float* bias,
    int zp_a,
    int m,
    int n,
    int k,
    float* out) {
    for (int row = 0; row < m; ++row) {
        for (int col = 0; col < n; ++col) {
            std::int32_t sum = 0;
            for (int kk = 0; kk < k; ++kk) {
                const std::int32_t centered_a = static_cast<std::int32_t>(a[static_cast<std::size_t>(row) * k + kk]) - zp_a;
                sum += centered_a * static_cast<std::int32_t>(b[static_cast<std::size_t>(kk) * n + col]);
            }
            out[static_cast<std::size_t>(row) * n + col] = static_cast<float>(sum) * scales[col] + bias[col];
        }
    }
}

BenchStats bench_int8_affine(
    const std::uint8_t* a,
    const std::int8_t* packed_b,
    const std::int32_t* b_col_sums,
    const float* scales,
    const float* bias,
    int zp_a,
    int m,
    int n,
    int k,
    std::int32_t* raw,
    float* out,
    int threads,
    int warmup,
    int iterations) {
    for (int i = 0; i < warmup; ++i) {
        matmul_u8s8_i32_avx2(a, packed_b, m, n, k, raw, threads);
        affine_epilogue_u8s8_to_f32(raw, b_col_sums, scales, bias, zp_a, m, n, out);
    }
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(iterations));
    for (int i = 0; i < iterations; ++i) {
        const auto start = std::chrono::steady_clock::now();
        matmul_u8s8_i32_avx2(a, packed_b, m, n, k, raw, threads);
        affine_epilogue_u8s8_to_f32(raw, b_col_sums, scales, bias, zp_a, m, n, out);
        const auto end = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(end - start).count());
    }
    return summarize(std::move(samples));
}

#if defined(NEMOTRON_NATIVE_HAVE_CBLAS)
BenchStats bench_sgemm(
    const std::vector<float>& a,
    const std::vector<float>& b_transposed,
    int m,
    int n,
    int k,
    std::vector<float>& c,
    int threads,
    int warmup,
    int iterations) {
#if defined(NEMOTRON_NATIVE_HAVE_OPENBLAS)
    openblas_set_num_threads(threads);
#else
    (void)threads;
#endif
    for (int i = 0; i < warmup; ++i) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, n, k, 1.0F, a.data(), k, b_transposed.data(), k, 0.0F, c.data(), n);
    }
    std::vector<double> samples;
    samples.reserve(static_cast<std::size_t>(iterations));
    for (int i = 0; i < iterations; ++i) {
        const auto start = std::chrono::steady_clock::now();
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, m, n, k, 1.0F, a.data(), k, b_transposed.data(), k, 0.0F, c.data(), n);
        const auto end = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(end - start).count());
    }
    return summarize(std::move(samples));
}
#endif

std::int64_t checksum(const std::vector<std::int32_t>& values) {
    std::int64_t sum = 0;
    for (const auto value : values) sum += value;
    return sum;
}

int max_abs_diff(const std::vector<std::int32_t>& a, const std::vector<std::int32_t>& b) {
    int diff = 0;
    for (std::size_t i = 0; i < a.size(); ++i) diff = std::max(diff, std::abs(a[i] - b[i]));
    return diff;
}

std::size_t mismatch_count(const std::vector<std::int32_t>& a, const std::vector<std::int32_t>& b) {
    std::size_t count = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) ++count;
    }
    return count;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float diff = 0.0F;
    for (std::size_t i = 0; i < a.size(); ++i) diff = std::max(diff, std::fabs(a[i] - b[i]));
    return diff;
}

void print_stats(const char* label, const BenchStats& stats, double gops) {
    const double mean_gops = stats.mean_ms > 0.0 ? gops / (stats.mean_ms / 1000.0) : 0.0;
    std::cout << "    " << label << ": mean_ms=" << stats.mean_ms << " min_ms=" << stats.min_ms
              << " max_ms=" << stats.max_ms << " throughput_gops=" << mean_gops << " samples_ms=[";
    for (std::size_t i = 0; i < stats.samples_ms.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << stats.samples_ms[i];
    }
    std::cout << "]\n";
}

void run_shape(const Shape& shape) {
    const int warmup = 2;
    const int iterations = 7;
    const double gops = (2.0 * static_cast<double>(shape.m) * shape.n * shape.k) / 1.0e9;
    std::vector<std::uint8_t> a(static_cast<std::size_t>(shape.m) * shape.k);
    std::vector<std::int8_t> b(static_cast<std::size_t>(shape.k) * shape.n);
    fill_inputs(a, b, shape.m, shape.n, shape.k);

    std::vector<std::int8_t> packed_b;
    const auto pack_start = std::chrono::steady_clock::now();
    pack_b_pair16(b.data(), shape.n, shape.k, packed_b);
    const auto pack_end = std::chrono::steady_clock::now();
    const double pack_ms = std::chrono::duration<double, std::milli>(pack_end - pack_start).count();

    std::vector<std::int32_t> ref(static_cast<std::size_t>(shape.m) * shape.n);
    std::vector<std::int32_t> out(ref.size());
    reference_u8s8_i32(a.data(), b.data(), shape.m, shape.n, shape.k, ref.data());
    matmul_u8s8_i32_avx2(a.data(), packed_b.data(), shape.m, shape.n, shape.k, out.data(), 1);
    const int diff = max_abs_diff(ref, out);
    if (diff != 0) throw std::runtime_error(std::string("AVX2 int8 correctness failed for ") + shape.name);

    std::cout << "\nshape=" << shape.name << " M=" << shape.m << " N=" << shape.n << " K=" << shape.k
              << " packed_b_mb=" << (static_cast<double>(packed_b.size()) / (1024.0 * 1024.0))
              << " one_time_pack_ms=" << pack_ms << " checksum=" << checksum(out) << "\n";

    for (const int threads : {1, 2, 4, 8}) {
        std::fill(out.begin(), out.end(), 0);
        const auto stats = bench_int8(a.data(), packed_b.data(), shape.m, shape.n, shape.k, out.data(), threads, warmup, iterations);
        std::ostringstream label;
        label << "avx2_u8s8_i32_threads_" << threads;
        print_stats(label.str().c_str(), stats, gops);
    }

#if defined(NEMOTRON_NATIVE_HAVE_CBLAS)
    std::vector<float> af(a.size());
    std::vector<float> bf_transposed(b.size());
    std::vector<float> cf(static_cast<std::size_t>(shape.m) * shape.n);
    for (std::size_t i = 0; i < a.size(); ++i) af[i] = static_cast<float>(a[i]);
    for (int kk = 0; kk < shape.k; ++kk) {
        for (int col = 0; col < shape.n; ++col) {
            bf_transposed[static_cast<std::size_t>(col) * shape.k + kk] = static_cast<float>(b[static_cast<std::size_t>(kk) * shape.n + col]);
        }
    }
    for (const int threads : {1, 2, 4, 8}) {
        std::fill(cf.begin(), cf.end(), 0.0F);
        const auto stats = bench_sgemm(af, bf_transposed, shape.m, shape.n, shape.k, cf, threads, warmup, iterations);
        std::ostringstream label;
        label << "openblas_sgemm_threads_" << threads;
        print_stats(label.str().c_str(), stats, gops);
    }
#else
    std::cout << "    openblas_sgemm: unavailable (CBLAS not found at build time)\n";
#endif
}

void run_realistic_quant_shape(const Shape& shape) {
    const int warmup = 2;
    const int iterations = 7;
    const int zp_a = 128;
    const double gops = (2.0 * static_cast<double>(shape.m) * shape.n * shape.k) / 1.0e9;

    std::vector<std::uint8_t> a(static_cast<std::size_t>(shape.m) * shape.k);
    std::vector<std::int8_t> b(static_cast<std::size_t>(shape.k) * shape.n);
    std::vector<std::int8_t> packed_b;
    std::vector<std::int32_t> ref(static_cast<std::size_t>(shape.m) * shape.n);
    std::vector<std::int32_t> raw(ref.size());

    // Falsification probe: full-range u8/s8 is not safe with vpmaddubsw because pair sums saturate at int16.
    fill_quant_inputs(a, b, shape.m, shape.n, shape.k, 0, 255, -127, 127, 0x5a7f1234U);
    pack_b_pair16(b.data(), shape.n, shape.k, packed_b);
    reference_u8s8_i32(a.data(), b.data(), shape.m, shape.n, shape.k, ref.data());
    matmul_u8s8_i32_avx2(a.data(), packed_b.data(), shape.m, shape.n, shape.k, raw.data(), 1);
    const int full_range_diff = max_abs_diff(ref, raw);
    const auto full_range_mismatches = mismatch_count(ref, raw);

    // Bounded realistic-ish probe: asymmetric activations around zp=128, symmetric int8 weights,
    // column scales, bias, and fp32 epilogue. The ranges keep every two-product pair inside int16.
    fill_quant_inputs(a, b, shape.m, shape.n, shape.k, 113, 143, -64, 63, 0x71a9beefU);
    const auto pack_start = std::chrono::steady_clock::now();
    pack_b_pair16(b.data(), shape.n, shape.k, packed_b);
    const auto pack_end = std::chrono::steady_clock::now();
    const double pack_ms = std::chrono::duration<double, std::milli>(pack_end - pack_start).count();
    std::vector<std::int32_t> col_sums;
    column_sums(b.data(), shape.n, shape.k, col_sums);
    std::vector<float> scales, bias;
    make_scales_and_bias(shape.n, scales, bias);
    std::vector<float> ref_f32(raw.size());
    std::vector<float> out_f32(raw.size());
    reference_affine_u8s8_f32(a.data(), b.data(), scales.data(), bias.data(), zp_a, shape.m, shape.n, shape.k, ref_f32.data());
    matmul_u8s8_i32_avx2(a.data(), packed_b.data(), shape.m, shape.n, shape.k, raw.data(), 1);
    affine_epilogue_u8s8_to_f32(raw.data(), col_sums.data(), scales.data(), bias.data(), zp_a, shape.m, shape.n, out_f32.data());
    const float affine_diff = max_abs_diff(ref_f32, out_f32);
    if (affine_diff > 1.0e-5F) throw std::runtime_error(std::string("affine int8 fp32 epilogue mismatch for ") + shape.name);

    std::cout << "\nrealistic_quant_shape=" << shape.name << " M=" << shape.m << " N=" << shape.n << " K=" << shape.k
              << " full_range_saturation_max_abs=" << full_range_diff
              << " full_range_saturation_mismatches=" << full_range_mismatches << "/" << raw.size()
              << " bounded_pack_ms=" << pack_ms << " affine_max_abs=" << affine_diff << "\n";
    for (const int threads : {1, 4}) {
        std::fill(raw.begin(), raw.end(), 0);
        std::fill(out_f32.begin(), out_f32.end(), 0.0F);
        const auto stats = bench_int8_affine(
            a.data(), packed_b.data(), col_sums.data(), scales.data(), bias.data(), zp_a,
            shape.m, shape.n, shape.k, raw.data(), out_f32.data(), threads, warmup, iterations);
        std::ostringstream label;
        label << "avx2_u8s8_affine_f32_threads_" << threads;
        print_stats(label.str().c_str(), stats, gops);
    }
}

}  // namespace

int main() {
    try {
        std::cout << "nemotron native AVX2 int8 GEMM spike\n";
        std::cout << "build_type=Release-required compile_flags=-O3,-mavx2,-mfma,-mssse3,-msse4.1\n";
        std::cout << "cpu_flags avx2=" << (cpu_has_flag("avx2") ? "yes" : "no")
                  << " fma=" << (cpu_has_flag("fma") ? "yes" : "no")
                  << " ssse3=" << (cpu_has_flag("ssse3") ? "yes" : "no")
                  << " f16c=" << (cpu_has_flag("f16c") ? "yes" : "no") << "\n";
        std::cout << "power_source=" << power_source() << " rss_start_kib=" << rss_kib("VmRSS:")
                  << " peak_start_kib=" << rss_kib("VmHWM:") << "\n";
        std::cout << "quant_contract=uint8 activations in [0,15], int8 weights in [-8,7], int32 output; ranges avoid vpmaddubsw saturation\n";
        std::cout << "note=threaded int8 path partitions N blocks and includes std::thread launch/join overhead per call\n";

        const std::vector<Shape> shapes = {
            {"ffn_expand", 4, 4096, 1024},
            {"ffn_contract", 4, 1024, 4096},
            {"attention_projection", 4, 1024, 1024},
        };
        for (const auto& shape : shapes) run_shape(shape);
        for (const auto& shape : shapes) run_realistic_quant_shape(shape);
        std::cout << "\nrss_end_kib=" << rss_kib("VmRSS:") << " peak_end_kib=" << rss_kib("VmHWM:") << "\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n";
        return 1;
    }
}
