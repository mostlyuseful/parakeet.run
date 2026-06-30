#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <limits>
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

namespace fs = std::filesystem;

namespace {

#ifndef NEMOTRON_Q4_SPIKE_M
#define NEMOTRON_Q4_SPIKE_M 4
#endif
constexpr int M = NEMOTRON_Q4_SPIKE_M;
#ifndef NEMOTRON_Q4_SPIKE_K
#define NEMOTRON_Q4_SPIKE_K 1024
#endif
#ifndef NEMOTRON_Q4_SPIKE_N
#define NEMOTRON_Q4_SPIKE_N 4096
#endif
#ifndef NEMOTRON_Q4_SPIKE_DEFAULT_FIXTURE
#define NEMOTRON_Q4_SPIKE_DEFAULT_FIXTURE ".tmp/nemotron-native-kernels-fixtures/steady_zero_layer0_ffn1"
#endif
constexpr int K = NEMOTRON_Q4_SPIKE_K;
constexpr int N = NEMOTRON_Q4_SPIKE_N;
constexpr int Block = 128;
constexpr int KBlocks = K / Block;
constexpr int NBlockCols = 16;
constexpr int KPairs = Block / 2;

struct BenchStats {
    double mean_ms = 0.0;
    double min_ms = std::numeric_limits<double>::infinity();
    double max_ms = 0.0;
    std::vector<double> samples_ms;
};

long rss_kib(const char* key) {
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind(key, 0) != 0) continue;
        long value = -1;
        std::stringstream ss(line.substr(std::strlen(key)));
        ss >> value;
        return value;
    }
    return -1;
}

std::string read_first_line(const std::string& path) {
    std::ifstream in(path);
    std::string line;
    std::getline(in, line);
    return line;
}

std::string power_source() {
    for (const auto& path : {"/sys/class/power_supply/AC/online", "/sys/class/power_supply/ACAD/online"}) {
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

template <typename T>
std::vector<T> read_binary(const fs::path& path, std::size_t count) {
    std::vector<T> values(count);
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("failed to open " + path.string());
    in.read(reinterpret_cast<char*>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(T)));
    if (in.gcount() != static_cast<std::streamsize>(values.size() * sizeof(T))) {
        throw std::runtime_error("short read from " + path.string());
    }
    return values;
}

BenchStats summarize(std::vector<double> samples) {
    BenchStats stats;
    stats.samples_ms = std::move(samples);
    double total = 0.0;
    for (const auto sample : stats.samples_ms) {
        total += sample;
        stats.min_ms = std::min(stats.min_ms, sample);
        stats.max_ms = std::max(stats.max_ms, sample);
    }
    stats.mean_ms = total / static_cast<double>(stats.samples_ms.size());
    return stats;
}

void repack_q4_tiles(const std::vector<std::uint8_t>& q4, std::vector<std::uint8_t>& packed_q4) {
    const int n_blocks = N / NBlockCols;
    packed_q4.assign(static_cast<std::size_t>(KBlocks) * n_blocks * KPairs * NBlockCols, 0);
    auto q4_byte = [&](int n, int kb, int kp) -> std::uint8_t {
        return q4[(static_cast<std::size_t>(n) * KBlocks + kb) * (Block / 2) + kp];
    };
    for (int kb = 0; kb < KBlocks; ++kb) {
        for (int nb = 0; nb < n_blocks; ++nb) {
            auto* dst = packed_q4.data() + (static_cast<std::size_t>(kb) * n_blocks + nb) * KPairs * NBlockCols;
            const int col0 = nb * NBlockCols;
            for (int kp = 0; kp < KPairs; ++kp) {
                for (int c = 0; c < NBlockCols; ++c) dst[kp * NBlockCols + c] = q4_byte(col0 + c, kb, kp);
            }
        }
    }
}

void reference_dequant_f32(
    const std::vector<float>& activation,
    const std::vector<std::uint8_t>& q4,
    const std::vector<float>& scales,
    std::vector<float>& output) {
    output.assign(static_cast<std::size_t>(M) * N, 0.0F);
    for (int row = 0; row < M; ++row) {
        for (int n = 0; n < N; ++n) {
            float sum = 0.0F;
            for (int kb = 0; kb < KBlocks; ++kb) {
                const float scale = scales[static_cast<std::size_t>(n) * KBlocks + kb];
                for (int kk = 0; kk < Block; ++kk) {
                    const auto byte = q4[(static_cast<std::size_t>(n) * KBlocks + kb) * (Block / 2) + kk / 2];
                    const int code = (kk & 1) ? (byte >> 4) : (byte & 0x0F);
                    sum += activation[static_cast<std::size_t>(row) * K + kb * Block + kk] * static_cast<float>(code - 8) * scale;
                }
            }
            output[static_cast<std::size_t>(row) * N + n] = sum;
        }
    }
}

void kernel_range(
    const float* activation,
    const std::uint8_t* packed_q4,
    const float* scales,
    int nb_begin,
    int nb_end,
    float* output) {
    const int n_blocks = N / NBlockCols;
    const __m128i mask4 = _mm_set1_epi8(0x0F);
    const __m256 eight = _mm256_set1_ps(8.0F);
    for (int row = 0; row < M; ++row) {
        for (int nb = nb_begin; nb < nb_end; ++nb) {
            __m256 out_lo = _mm256_setzero_ps();
            __m256 out_hi = _mm256_setzero_ps();
            for (int kb = 0; kb < KBlocks; ++kb) {
                alignas(32) float scale_buf[16];
                for (int c = 0; c < NBlockCols; ++c) {
                    scale_buf[c] = scales[static_cast<std::size_t>(nb * NBlockCols + c) * KBlocks + kb];
                }
                const __m256 scale_lo = _mm256_load_ps(scale_buf + 0);
                const __m256 scale_hi = _mm256_load_ps(scale_buf + 8);
                const auto* q4_block = packed_q4 + (static_cast<std::size_t>(kb) * n_blocks + nb) * KPairs * NBlockCols;
                const auto* a_block = activation + static_cast<std::size_t>(row) * K + kb * Block;
                for (int kp = 0; kp < KPairs; ++kp) {
                    const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4_block + kp * NBlockCols));
                    const __m128i lo4 = _mm_and_si128(bytes, mask4);
                    const __m128i hi4 = _mm_and_si128(_mm_srli_epi16(bytes, 4), mask4);
                    const __m256 lo_codes_lo = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo4)), eight);
                    const __m256 lo_codes_hi = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(lo4, 8))), eight);
                    const __m256 hi_codes_lo = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi4)), eight);
                    const __m256 hi_codes_hi = _mm256_sub_ps(_mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128(hi4, 8))), eight);
                    const __m256 a0 = _mm256_set1_ps(a_block[kp * 2 + 0]);
                    const __m256 a1 = _mm256_set1_ps(a_block[kp * 2 + 1]);
                    out_lo = _mm256_fmadd_ps(_mm256_mul_ps(a0, scale_lo), lo_codes_lo, out_lo);
                    out_hi = _mm256_fmadd_ps(_mm256_mul_ps(a0, scale_hi), lo_codes_hi, out_hi);
                    out_lo = _mm256_fmadd_ps(_mm256_mul_ps(a1, scale_lo), hi_codes_lo, out_lo);
                    out_hi = _mm256_fmadd_ps(_mm256_mul_ps(a1, scale_hi), hi_codes_hi, out_hi);
                }
            }
            auto* dst = output + static_cast<std::size_t>(row) * N + nb * NBlockCols;
            _mm256_storeu_ps(dst + 0, out_lo);
            _mm256_storeu_ps(dst + 8, out_hi);
        }
    }
}

void matmul_q4_fused(
    const std::vector<float>& activation,
    const std::vector<std::uint8_t>& packed_q4,
    const std::vector<float>& scales,
    std::vector<float>& output,
    int threads) {
    std::fill(output.begin(), output.end(), 0.0F);
    const int n_blocks = N / NBlockCols;
    threads = std::max(1, std::min(threads, n_blocks));
    if (threads == 1) {
        kernel_range(activation.data(), packed_q4.data(), scales.data(), 0, n_blocks, output.data());
        return;
    }
    std::vector<std::thread> workers;
    for (int t = 0; t < threads; ++t) {
        const int begin = (n_blocks * t) / threads;
        const int end = (n_blocks * (t + 1)) / threads;
        workers.emplace_back([&, begin, end]() {
            kernel_range(activation.data(), packed_q4.data(), scales.data(), begin, end, output.data());
        });
    }
    for (auto& worker : workers) worker.join();
}

BenchStats bench_kernel(
    const std::vector<float>& activation,
    const std::vector<std::uint8_t>& packed_q4,
    const std::vector<float>& scales,
    std::vector<float>& output,
    int threads,
    int warmup,
    int iterations) {
    for (int i = 0; i < warmup; ++i) matmul_q4_fused(activation, packed_q4, scales, output, threads);
    std::vector<double> samples;
    for (int i = 0; i < iterations; ++i) {
        const auto start = std::chrono::steady_clock::now();
        matmul_q4_fused(activation, packed_q4, scales, output, threads);
        const auto end = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(end - start).count());
    }
    return summarize(std::move(samples));
}

#if defined(NEMOTRON_NATIVE_HAVE_CBLAS)
void predequant_weight_t(const std::vector<std::uint8_t>& q4, const std::vector<float>& scales, std::vector<float>& weight_t) {
    weight_t.assign(static_cast<std::size_t>(N) * K, 0.0F);
    for (int n = 0; n < N; ++n) {
        for (int kb = 0; kb < KBlocks; ++kb) {
            const float scale = scales[static_cast<std::size_t>(n) * KBlocks + kb];
            for (int kk = 0; kk < Block; ++kk) {
                const auto byte = q4[(static_cast<std::size_t>(n) * KBlocks + kb) * (Block / 2) + kk / 2];
                const int code = (kk & 1) ? (byte >> 4) : (byte & 0x0F);
                weight_t[static_cast<std::size_t>(n) * K + kb * Block + kk] = static_cast<float>(code - 8) * scale;
            }
        }
    }
}

BenchStats bench_sgemm(const std::vector<float>& activation, const std::vector<float>& weight_t, std::vector<float>& output, int threads, int warmup, int iterations) {
#if defined(NEMOTRON_NATIVE_HAVE_OPENBLAS)
    openblas_set_num_threads(threads);
#else
    (void)threads;
#endif
    for (int i = 0; i < warmup; ++i) {
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.0F, activation.data(), K, weight_t.data(), K, 0.0F, output.data(), N);
    }
    std::vector<double> samples;
    for (int i = 0; i < iterations; ++i) {
        const auto start = std::chrono::steady_clock::now();
        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.0F, activation.data(), K, weight_t.data(), K, 0.0F, output.data(), N);
        const auto end = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(end - start).count());
    }
    return summarize(std::move(samples));
}
#endif

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float diff = 0.0F;
    for (std::size_t i = 0; i < a.size(); ++i) diff = std::max(diff, std::fabs(a[i] - b[i]));
    return diff;
}

float mean_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    double total = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i) total += std::fabs(static_cast<double>(a[i]) - static_cast<double>(b[i]));
    return static_cast<float>(total / static_cast<double>(a.size()));
}

void print_stats(const std::string& label, const BenchStats& stats) {
    std::cout << "  " << label << " mean_ms=" << stats.mean_ms << " min_ms=" << stats.min_ms << " max_ms=" << stats.max_ms << " samples_ms=[";
    for (std::size_t i = 0; i < stats.samples_ms.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << stats.samples_ms[i];
    }
    std::cout << "]\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const fs::path fixture = (argc > 1) ? fs::path(argv[1]) : fs::path(NEMOTRON_Q4_SPIKE_DEFAULT_FIXTURE);
        const auto activation = read_binary<float>(fixture / "activation_f32.bin", static_cast<std::size_t>(M) * K);
        const auto q4 = read_binary<std::uint8_t>(fixture / "weight_q4_u8.bin", static_cast<std::size_t>(N) * KBlocks * (Block / 2));
        const auto scales = read_binary<float>(fixture / "scales_f32.bin", static_cast<std::size_t>(N) * KBlocks);
        std::cout << "nemotron real-artifact AVX2 fused packed-q4/dequant FFN spike\n";
        std::cout << "fixture=" << fixture << " shape M=" << M << " N=" << N << " K=" << K << " block=" << Block << "\n";
        std::cout << "build_type=Release-required compile_flags=-O3,-mavx2,-mfma\n";
        std::cout << "cpu_flags avx2=" << (cpu_has_flag("avx2") ? "yes" : "no") << " fma=" << (cpu_has_flag("fma") ? "yes" : "no")
                  << " power_source=" << power_source() << " rss_start_kib=" << rss_kib("VmRSS:") << " peak_start_kib=" << rss_kib("VmHWM:") << "\n";
        std::vector<std::uint8_t> packed_q4;
        const auto pack_start = std::chrono::steady_clock::now();
        repack_q4_tiles(q4, packed_q4);
        const auto pack_end = std::chrono::steady_clock::now();
        std::cout << "one_time_q4_tile_repack_ms=" << std::chrono::duration<double, std::milli>(pack_end - pack_start).count()
                  << " tiled_q4_mb=" << (static_cast<double>(packed_q4.size()) / (1024.0 * 1024.0))
                  << " q4_plus_scales_mb=" << (static_cast<double>(q4.size() + scales.size() * sizeof(float)) / (1024.0 * 1024.0)) << "\n";
        std::vector<float> ref, out(static_cast<std::size_t>(M) * N);
        reference_dequant_f32(activation, q4, scales, ref);
        matmul_q4_fused(activation, packed_q4, scales, out, 1);
        std::cout << "q4_fused_vs_exact_dequant max_abs=" << max_abs_diff(out, ref) << " mean_abs=" << mean_abs_diff(out, ref) << "\n";
        const int warmup = 2;
        const int iterations = 7;
        for (const int threads : {1, 2, 4, 8}) {
            const auto stats = bench_kernel(activation, packed_q4, scales, out, threads, warmup, iterations);
            print_stats("avx2_q4_fused_dequant_threads_" + std::to_string(threads), stats);
        }
#if defined(NEMOTRON_NATIVE_HAVE_CBLAS)
        std::vector<float> weight_t;
        predequant_weight_t(q4, scales, weight_t);
        std::vector<float> blas_out(static_cast<std::size_t>(M) * N);
        for (const int threads : {1, 2, 4, 8}) {
            const auto stats = bench_sgemm(activation, weight_t, blas_out, threads, warmup, iterations);
            print_stats("openblas_predequant_sgemm_threads_" + std::to_string(threads), stats);
        }
#endif
        std::cout << "rss_end_kib=" << rss_kib("VmRSS:") << " peak_end_kib=" << rss_kib("VmHWM:") << "\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n";
        return 1;
    }
}
