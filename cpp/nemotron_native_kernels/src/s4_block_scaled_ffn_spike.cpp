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
#include <numeric>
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

constexpr int M = 4;
#ifndef NEMOTRON_S4_SPIKE_K
#define NEMOTRON_S4_SPIKE_K 1024
#endif
#ifndef NEMOTRON_S4_SPIKE_N
#define NEMOTRON_S4_SPIKE_N 4096
#endif
#ifndef NEMOTRON_S4_SPIKE_DEFAULT_FIXTURE
#define NEMOTRON_S4_SPIKE_DEFAULT_FIXTURE ".tmp/nemotron-native-kernels-fixtures/steady_zero_layer0_ffn1"
#endif
constexpr int K = NEMOTRON_S4_SPIKE_K;
constexpr int N = NEMOTRON_S4_SPIKE_N;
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
        std::string rest = line.substr(std::strlen(key));
        std::stringstream ss(rest);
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

void quantize_activation_u8(const std::vector<float>& activation, std::vector<std::uint8_t>& quantized, float& scale, int& zero_point) {
    const auto [min_it, max_it] = std::minmax_element(activation.begin(), activation.end());
    const float min_value = *min_it;
    const float max_value = *max_it;
    scale = (max_value > min_value) ? (max_value - min_value) / 255.0F : 1.0F;
    zero_point = static_cast<int>(std::lround(-min_value / scale));
    zero_point = std::clamp(zero_point, 0, 255);
    quantized.resize(activation.size());
    for (std::size_t i = 0; i < activation.size(); ++i) {
        const int q = static_cast<int>(std::lround(activation[i] / scale)) + zero_point;
        quantized[i] = static_cast<std::uint8_t>(std::clamp(q, 0, 255));
    }
}

void expand_and_pack_q4(
    const std::vector<std::uint8_t>& q4,
    std::vector<std::int8_t>& packed_s8,
    std::vector<std::int32_t>& block_col_sums) {
    const int n_blocks = N / NBlockCols;
    packed_s8.assign(static_cast<std::size_t>(KBlocks) * n_blocks * KPairs * 32, 0);
    block_col_sums.assign(static_cast<std::size_t>(KBlocks) * N, 0);

    auto code_at = [&](int n, int kb, int kk) -> std::int8_t {
        const auto byte = q4[(static_cast<std::size_t>(n) * KBlocks + kb) * (Block / 2) + kk / 2];
        const int code = (kk & 1) ? (byte >> 4) : (byte & 0x0F);
        return static_cast<std::int8_t>(code - 8);
    };

    for (int kb = 0; kb < KBlocks; ++kb) {
        for (int n = 0; n < N; ++n) {
            std::int32_t sum = 0;
            for (int kk = 0; kk < Block; ++kk) sum += code_at(n, kb, kk);
            block_col_sums[static_cast<std::size_t>(kb) * N + n] = sum;
        }
        for (int nb = 0; nb < n_blocks; ++nb) {
            auto* dst_block = packed_s8.data() + (static_cast<std::size_t>(kb) * n_blocks + nb) * KPairs * 32;
            const int col0 = nb * NBlockCols;
            for (int kp = 0; kp < KPairs; ++kp) {
                auto* dst = dst_block + static_cast<std::size_t>(kp) * 32;
                const int kk0 = kp * 2;
                const int kk1 = kk0 + 1;
                for (int c = 0; c < NBlockCols; ++c) {
                    dst[c * 2 + 0] = code_at(col0 + c, kb, kk0);
                    dst[c * 2 + 1] = code_at(col0 + c, kb, kk1);
                }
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
                const float wscale = scales[static_cast<std::size_t>(n) * KBlocks + kb];
                for (int kk = 0; kk < Block; ++kk) {
                    const auto byte = q4[(static_cast<std::size_t>(n) * KBlocks + kb) * (Block / 2) + kk / 2];
                    const int code = (kk & 1) ? (byte >> 4) : (byte & 0x0F);
                    const float w = static_cast<float>(code - 8) * wscale;
                    sum += activation[static_cast<std::size_t>(row) * K + kb * Block + kk] * w;
                }
            }
            output[static_cast<std::size_t>(row) * N + n] = sum;
        }
    }
}

void reference_quantized_f32(
    const std::vector<std::uint8_t>& activation_q,
    float activation_scale,
    int activation_zp,
    const std::vector<std::uint8_t>& q4,
    const std::vector<float>& scales,
    std::vector<float>& output) {
    output.assign(static_cast<std::size_t>(M) * N, 0.0F);
    for (int row = 0; row < M; ++row) {
        for (int n = 0; n < N; ++n) {
            float sum = 0.0F;
            for (int kb = 0; kb < KBlocks; ++kb) {
                std::int32_t raw = 0;
                std::int32_t wsum = 0;
                for (int kk = 0; kk < Block; ++kk) {
                    const auto byte = q4[(static_cast<std::size_t>(n) * KBlocks + kb) * (Block / 2) + kk / 2];
                    const int code = (kk & 1) ? (byte >> 4) : (byte & 0x0F);
                    const int w = code - 8;
                    raw += static_cast<int>(activation_q[static_cast<std::size_t>(row) * K + kb * Block + kk]) * w;
                    wsum += w;
                }
                sum += static_cast<float>(raw - activation_zp * wsum) * activation_scale * scales[static_cast<std::size_t>(n) * KBlocks + kb];
            }
            output[static_cast<std::size_t>(row) * N + n] = sum;
        }
    }
}

void kernel_block_range(
    const std::uint8_t* activation_q,
    const std::int8_t* packed_s8,
    const std::int32_t* block_col_sums,
    const float* scales,
    float activation_scale,
    int activation_zp,
    int nb_begin,
    int nb_end,
    float* output) {
    const int n_blocks = N / NBlockCols;
    const __m256i zero = _mm256_setzero_si256();
    const __m256 scale_a = _mm256_set1_ps(activation_scale);
    const __m256 zp = _mm256_set1_ps(static_cast<float>(activation_zp));
    for (int row = 0; row < M; ++row) {
        for (int nb = nb_begin; nb < nb_end; ++nb) {
            __m256 out_lo = _mm256_setzero_ps();
            __m256 out_hi = _mm256_setzero_ps();
            for (int kb = 0; kb < KBlocks; ++kb) {
                __m256i acc_lo = zero;
                __m256i acc_hi = zero;
                const auto* b_block = packed_s8 + (static_cast<std::size_t>(kb) * n_blocks + nb) * KPairs * 32;
                const auto* a_block = activation_q + static_cast<std::size_t>(row) * K + kb * Block;
                for (int kp = 0; kp < KPairs; ++kp) {
                    const auto a0 = static_cast<unsigned>(a_block[kp * 2 + 0]);
                    const auto a1 = static_cast<unsigned>(a_block[kp * 2 + 1]);
                    const __m256i avec = _mm256_set1_epi16(static_cast<short>((a1 << 8U) | a0));
                    const __m256i bvec = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b_block + static_cast<std::size_t>(kp) * 32));
                    const __m256i prod16 = _mm256_maddubs_epi16(avec, bvec);
                    const __m128i lo16 = _mm256_castsi256_si128(prod16);
                    const __m128i hi16 = _mm256_extracti128_si256(prod16, 1);
                    acc_lo = _mm256_add_epi32(acc_lo, _mm256_cvtepi16_epi32(lo16));
                    acc_hi = _mm256_add_epi32(acc_hi, _mm256_cvtepi16_epi32(hi16));
                }
                const auto* sums = block_col_sums + static_cast<std::size_t>(kb) * N + nb * NBlockCols;
                const auto* scale_ptr = scales + static_cast<std::size_t>(nb) * NBlockCols * KBlocks + kb;
                alignas(32) float scale_buf[16];
                for (int c = 0; c < 16; ++c) scale_buf[c] = scale_ptr[static_cast<std::size_t>(c) * KBlocks];
                const __m256 centered_lo = _mm256_sub_ps(_mm256_cvtepi32_ps(acc_lo), _mm256_mul_ps(zp, _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sums + 0)))));
                const __m256 centered_hi = _mm256_sub_ps(_mm256_cvtepi32_ps(acc_hi), _mm256_mul_ps(zp, _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sums + 8)))));
                out_lo = _mm256_fmadd_ps(centered_lo, _mm256_mul_ps(scale_a, _mm256_load_ps(scale_buf + 0)), out_lo);
                out_hi = _mm256_fmadd_ps(centered_hi, _mm256_mul_ps(scale_a, _mm256_load_ps(scale_buf + 8)), out_hi);
            }
            auto* dst = output + static_cast<std::size_t>(row) * N + nb * NBlockCols;
            _mm256_storeu_ps(dst + 0, out_lo);
            _mm256_storeu_ps(dst + 8, out_hi);
        }
    }
}

void matmul_s4u8_block_scaled(
    const std::vector<std::uint8_t>& activation_q,
    const std::vector<std::int8_t>& packed_s8,
    const std::vector<std::int32_t>& block_col_sums,
    const std::vector<float>& scales,
    float activation_scale,
    int activation_zp,
    std::vector<float>& output,
    int threads) {
    output.assign(static_cast<std::size_t>(M) * N, 0.0F);
    const int n_blocks = N / NBlockCols;
    threads = std::max(1, std::min(threads, n_blocks));
    if (threads == 1) {
        kernel_block_range(activation_q.data(), packed_s8.data(), block_col_sums.data(), scales.data(), activation_scale, activation_zp, 0, n_blocks, output.data());
        return;
    }
    std::vector<std::thread> workers;
    for (int t = 0; t < threads; ++t) {
        const int begin = (n_blocks * t) / threads;
        const int end = (n_blocks * (t + 1)) / threads;
        workers.emplace_back([&, begin, end]() {
            kernel_block_range(activation_q.data(), packed_s8.data(), block_col_sums.data(), scales.data(), activation_scale, activation_zp, begin, end, output.data());
        });
    }
    for (auto& worker : workers) worker.join();
}

BenchStats bench_kernel(
    const std::vector<std::uint8_t>& activation_q,
    const std::vector<std::int8_t>& packed_s8,
    const std::vector<std::int32_t>& block_col_sums,
    const std::vector<float>& scales,
    float activation_scale,
    int activation_zp,
    std::vector<float>& output,
    int threads,
    int warmup,
    int iterations) {
    for (int i = 0; i < warmup; ++i) matmul_s4u8_block_scaled(activation_q, packed_s8, block_col_sums, scales, activation_scale, activation_zp, output, threads);
    std::vector<double> samples;
    for (int i = 0; i < iterations; ++i) {
        const auto start = std::chrono::steady_clock::now();
        matmul_s4u8_block_scaled(activation_q, packed_s8, block_col_sums, scales, activation_scale, activation_zp, output, threads);
        const auto end = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(end - start).count());
    }
    return summarize(std::move(samples));
}

#if defined(NEMOTRON_NATIVE_HAVE_CBLAS)
void predequant_weight_transposed(const std::vector<std::uint8_t>& q4, const std::vector<float>& scales, std::vector<float>& weight_t) {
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
        const fs::path fixture = (argc > 1) ? fs::path(argv[1]) : fs::path(NEMOTRON_S4_SPIKE_DEFAULT_FIXTURE);
        const auto activation = read_binary<float>(fixture / "activation_f32.bin", static_cast<std::size_t>(M) * K);
        const auto q4 = read_binary<std::uint8_t>(fixture / "weight_q4_u8.bin", static_cast<std::size_t>(N) * KBlocks * (Block / 2));
        const auto scales = read_binary<float>(fixture / "scales_f32.bin", static_cast<std::size_t>(N) * KBlocks);

        std::cout << "nemotron real-artifact AVX2 block-scaled s4/u8 FFN spike\n";
        std::cout << "fixture=" << fixture << " shape M=" << M << " N=" << N << " K=" << K << " block=" << Block << "\n";
        std::cout << "build_type=Release-required compile_flags=-O3,-mavx2,-mfma,-mssse3,-msse4.1\n";
        std::cout << "cpu_flags avx2=" << (cpu_has_flag("avx2") ? "yes" : "no") << " fma=" << (cpu_has_flag("fma") ? "yes" : "no")
                  << " ssse3=" << (cpu_has_flag("ssse3") ? "yes" : "no") << " power_source=" << power_source()
                  << " rss_start_kib=" << rss_kib("VmRSS:") << " peak_start_kib=" << rss_kib("VmHWM:") << "\n";

        std::vector<std::uint8_t> activation_q;
        float activation_scale = 1.0F;
        int activation_zp = 0;
        quantize_activation_u8(activation, activation_q, activation_scale, activation_zp);
        const auto [amin, amax] = std::minmax_element(activation.begin(), activation.end());
        std::cout << "activation_min=" << *amin << " activation_max=" << *amax << " activation_scale=" << activation_scale << " activation_zp=" << activation_zp << "\n";

        std::vector<std::int8_t> packed_s8;
        std::vector<std::int32_t> block_col_sums;
        const auto pack_start = std::chrono::steady_clock::now();
        expand_and_pack_q4(q4, packed_s8, block_col_sums);
        const auto pack_end = std::chrono::steady_clock::now();
        const double pack_ms = std::chrono::duration<double, std::milli>(pack_end - pack_start).count();
        std::cout << "one_time_expand_pack_ms=" << pack_ms << " packed_s8_mb=" << (static_cast<double>(packed_s8.size()) / (1024.0 * 1024.0))
                  << " q4_plus_scales_mb=" << (static_cast<double>(q4.size() + scales.size() * sizeof(float)) / (1024.0 * 1024.0)) << "\n";

        std::vector<float> ref_exact, ref_quant, simd_out(static_cast<std::size_t>(M) * N);
        reference_dequant_f32(activation, q4, scales, ref_exact);
        reference_quantized_f32(activation_q, activation_scale, activation_zp, q4, scales, ref_quant);
        matmul_s4u8_block_scaled(activation_q, packed_s8, block_col_sums, scales, activation_scale, activation_zp, simd_out, 1);
        std::cout << "simd_vs_scalar_quant max_abs=" << max_abs_diff(simd_out, ref_quant) << " mean_abs=" << mean_abs_diff(simd_out, ref_quant) << "\n";
        std::cout << "quant_vs_exact_dequant max_abs=" << max_abs_diff(ref_quant, ref_exact) << " mean_abs=" << mean_abs_diff(ref_quant, ref_exact) << "\n";

        const int warmup = 2;
        const int iterations = 7;
        for (const int threads : {1, 2, 4, 8}) {
            const auto stats = bench_kernel(activation_q, packed_s8, block_col_sums, scales, activation_scale, activation_zp, simd_out, threads, warmup, iterations);
            print_stats("avx2_s4u8_blockscaled_threads_" + std::to_string(threads), stats);
        }

#if defined(NEMOTRON_NATIVE_HAVE_CBLAS)
        std::vector<float> weight_t;
        const auto deq_start = std::chrono::steady_clock::now();
        predequant_weight_transposed(q4, scales, weight_t);
        const auto deq_end = std::chrono::steady_clock::now();
        std::vector<float> blas_out(static_cast<std::size_t>(M) * N);
        std::cout << "one_time_fp32_predequant_ms=" << std::chrono::duration<double, std::milli>(deq_end - deq_start).count()
                  << " fp32_weight_mb=" << (static_cast<double>(weight_t.size() * sizeof(float)) / (1024.0 * 1024.0)) << "\n";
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
