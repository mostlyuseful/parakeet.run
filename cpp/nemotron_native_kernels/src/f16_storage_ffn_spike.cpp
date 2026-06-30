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

constexpr int M = 4;
#ifndef NEMOTRON_F16_SPIKE_K
#define NEMOTRON_F16_SPIKE_K 1024
#endif
#ifndef NEMOTRON_F16_SPIKE_N
#define NEMOTRON_F16_SPIKE_N 4096
#endif
#ifndef NEMOTRON_F16_SPIKE_DEFAULT_FIXTURE
#define NEMOTRON_F16_SPIKE_DEFAULT_FIXTURE ".tmp/nemotron-native-kernels-fixtures/steady_zero_layer0_ffn1"
#endif
constexpr int K = NEMOTRON_F16_SPIKE_K;
constexpr int N = NEMOTRON_F16_SPIKE_N;
constexpr int Block = 128;
constexpr int KBlocks = K / Block;
constexpr int NBlockCols = 16;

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
    if (in.gcount() != static_cast<std::streamsize>(values.size() * sizeof(T))) throw std::runtime_error("short read from " + path.string());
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

void dequant_weight_f32_transposed(const std::vector<std::uint8_t>& q4, const std::vector<float>& scales, std::vector<float>& weight_t) {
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

void pack_weight_f16_by_k(const std::vector<float>& weight_t, std::vector<std::uint16_t>& packed) {
    packed.assign(static_cast<std::size_t>(K) * N, 0);
    for (int k = 0; k < K; ++k) {
        for (int n = 0; n < N; ++n) {
            packed[static_cast<std::size_t>(k) * N + n] = static_cast<std::uint16_t>(_cvtss_sh(weight_t[static_cast<std::size_t>(n) * K + k], _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        }
    }
}

void reference_sgemm_scalar(const std::vector<float>& activation, const std::vector<float>& weight_t, std::vector<float>& output) {
    output.assign(static_cast<std::size_t>(M) * N, 0.0F);
    for (int row = 0; row < M; ++row) {
        for (int n = 0; n < N; ++n) {
            float sum = 0.0F;
            for (int k = 0; k < K; ++k) sum += activation[static_cast<std::size_t>(row) * K + k] * weight_t[static_cast<std::size_t>(n) * K + k];
            output[static_cast<std::size_t>(row) * N + n] = sum;
        }
    }
}

void kernel_range(const float* activation, const std::uint16_t* packed, int nb_begin, int nb_end, float* output) {
    for (int row = 0; row < M; ++row) {
        for (int nb = nb_begin; nb < nb_end; ++nb) {
            __m256 acc_lo = _mm256_setzero_ps();
            __m256 acc_hi = _mm256_setzero_ps();
            for (int k = 0; k < K; ++k) {
                const __m256 a = _mm256_set1_ps(activation[static_cast<std::size_t>(row) * K + k]);
                const auto* b = packed + static_cast<std::size_t>(k) * N + nb * NBlockCols;
                const __m256 b_lo = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 0)));
                const __m256 b_hi = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(b + 8)));
                acc_lo = _mm256_fmadd_ps(a, b_lo, acc_lo);
                acc_hi = _mm256_fmadd_ps(a, b_hi, acc_hi);
            }
            auto* dst = output + static_cast<std::size_t>(row) * N + nb * NBlockCols;
            _mm256_storeu_ps(dst + 0, acc_lo);
            _mm256_storeu_ps(dst + 8, acc_hi);
        }
    }
}

void matmul_f16_weight_f32out(const std::vector<float>& activation, const std::vector<std::uint16_t>& packed, std::vector<float>& output, int threads) {
    output.assign(static_cast<std::size_t>(M) * N, 0.0F);
    const int n_blocks = N / NBlockCols;
    threads = std::max(1, std::min(threads, n_blocks));
    if (threads == 1) {
        kernel_range(activation.data(), packed.data(), 0, n_blocks, output.data());
        return;
    }
    std::vector<std::thread> workers;
    for (int t = 0; t < threads; ++t) {
        const int begin = (n_blocks * t) / threads;
        const int end = (n_blocks * (t + 1)) / threads;
        workers.emplace_back([&, begin, end]() { kernel_range(activation.data(), packed.data(), begin, end, output.data()); });
    }
    for (auto& worker : workers) worker.join();
}

BenchStats bench_kernel(const std::vector<float>& activation, const std::vector<std::uint16_t>& packed, std::vector<float>& output, int threads, int warmup, int iterations) {
    for (int i = 0; i < warmup; ++i) matmul_f16_weight_f32out(activation, packed, output, threads);
    std::vector<double> samples;
    for (int i = 0; i < iterations; ++i) {
        const auto start = std::chrono::steady_clock::now();
        matmul_f16_weight_f32out(activation, packed, output, threads);
        const auto end = std::chrono::steady_clock::now();
        samples.push_back(std::chrono::duration<double, std::milli>(end - start).count());
    }
    return summarize(std::move(samples));
}

#if defined(NEMOTRON_NATIVE_HAVE_CBLAS)
BenchStats bench_sgemm(const std::vector<float>& activation, const std::vector<float>& weight_t, std::vector<float>& output, int threads, int warmup, int iterations) {
#if defined(NEMOTRON_NATIVE_HAVE_OPENBLAS)
    openblas_set_num_threads(threads);
#else
    (void)threads;
#endif
    for (int i = 0; i < warmup; ++i) cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, M, N, K, 1.0F, activation.data(), K, weight_t.data(), K, 0.0F, output.data(), N);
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
        const fs::path fixture = (argc > 1) ? fs::path(argv[1]) : fs::path(NEMOTRON_F16_SPIKE_DEFAULT_FIXTURE);
        const auto activation = read_binary<float>(fixture / "activation_f32.bin", static_cast<std::size_t>(M) * K);
        const auto q4 = read_binary<std::uint8_t>(fixture / "weight_q4_u8.bin", static_cast<std::size_t>(N) * KBlocks * (Block / 2));
        const auto scales = read_binary<float>(fixture / "scales_f32.bin", static_cast<std::size_t>(N) * KBlocks);

        std::cout << "nemotron real-artifact F16C fp16-storage FFN spike\n";
        std::cout << "fixture=" << fixture << " shape M=" << M << " N=" << N << " K=" << K << "\n";
        std::cout << "build_type=Release-required compile_flags=-O3,-mavx2,-mfma,-mf16c\n";
        std::cout << "cpu_flags avx2=" << (cpu_has_flag("avx2") ? "yes" : "no") << " fma=" << (cpu_has_flag("fma") ? "yes" : "no")
                  << " f16c=" << (cpu_has_flag("f16c") ? "yes" : "no") << " power_source=" << power_source()
                  << " rss_start_kib=" << rss_kib("VmRSS:") << " peak_start_kib=" << rss_kib("VmHWM:") << "\n";

        std::vector<float> weight_t;
        const auto deq_start = std::chrono::steady_clock::now();
        dequant_weight_f32_transposed(q4, scales, weight_t);
        const auto deq_end = std::chrono::steady_clock::now();
        std::vector<std::uint16_t> packed_f16;
        const auto pack_start = std::chrono::steady_clock::now();
        pack_weight_f16_by_k(weight_t, packed_f16);
        const auto pack_end = std::chrono::steady_clock::now();
        std::cout << "one_time_fp32_dequant_ms=" << std::chrono::duration<double, std::milli>(deq_end - deq_start).count()
                  << " one_time_f16_pack_ms=" << std::chrono::duration<double, std::milli>(pack_end - pack_start).count()
                  << " f16_weight_mb=" << (static_cast<double>(packed_f16.size() * sizeof(std::uint16_t)) / (1024.0 * 1024.0))
                  << " fp32_weight_mb=" << (static_cast<double>(weight_t.size() * sizeof(float)) / (1024.0 * 1024.0)) << "\n";

        std::vector<float> ref, out(static_cast<std::size_t>(M) * N);
        reference_sgemm_scalar(activation, weight_t, ref);
        matmul_f16_weight_f32out(activation, packed_f16, out, 1);
        std::cout << "f16_vs_exact_dequant max_abs=" << max_abs_diff(out, ref) << " mean_abs=" << mean_abs_diff(out, ref) << "\n";

        const int warmup = 2;
        const int iterations = 7;
        for (const int threads : {1, 2, 4, 8}) {
            const auto stats = bench_kernel(activation, packed_f16, out, threads, warmup, iterations);
            print_stats("avx2_f16_weight_f32out_threads_" + std::to_string(threads), stats);
        }
#if defined(NEMOTRON_NATIVE_HAVE_CBLAS)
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
