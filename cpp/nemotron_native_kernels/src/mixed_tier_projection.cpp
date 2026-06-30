#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

struct Variant {
    std::string name;
    double ffn1_mb;
    double ffn2_mb;
    double projected_rss_mb;
    double ffn_pair_4t_ms;
    double projected_24_layer_ffn_ms;
    std::string quality_risk;
    std::string recommendation;
};

int main_impl() {
    // Constants from the documented direct gate and native real-artifact spikes.
    constexpr double direct_ffn_predequant_chunk_rss_mb = 2347.0;
    constexpr double ffn1_fp32_total_mb = 768.0;   // 48 expansion linears, 16MB each.
    constexpr double ffn2_fp32_total_mb = 768.0;   // 48 contraction linears, 16MB each.
    constexpr double ffn1_s8_scales_total_mb = 198.0;  // 48 expansion linears, ~4MB s8 + ~0.125MB scales each.
    constexpr double ffn2_s8_scales_total_mb = 198.0;  // 48 contraction linears, ~4MB s8 + ~0.125MB scales each.

    // Representative 4-thread real-artifact timings on battery. These are per feed-forward module
    // (one linear1 + one linear2), not a full encoder layer. Each FastConformer layer has two FF modules.
    constexpr double s4_ffn1_4t_ms = 0.49;      // midpoint of ~0.44-0.53ms.
    constexpr double s4_ffn2_4t_ms = 0.54;      // midpoint of ~0.50-0.58ms.
    constexpr double fp32_ffn1_min_ms = 0.85;   // stable/best observed OpenBLAS-ish range.
    constexpr double fp32_ffn2_min_ms = 0.43;   // stable/best observed OpenBLAS-ish range.

    const auto rss_with = [](double ffn1_mb, double ffn2_mb) {
        return direct_ffn_predequant_chunk_rss_mb - (ffn1_fp32_total_mb + ffn2_fp32_total_mb) + ffn1_mb + ffn2_mb;
    };
    const auto full_ffn_ms = [](double linear1_ms, double linear2_ms) {
        return 24.0 * 2.0 * (linear1_ms + linear2_ms);
    };

    const std::vector<Variant> variants = {
        {
            "baseline_ffn_fp32_predequant",
            ffn1_fp32_total_mb,
            ffn2_fp32_total_mb,
            rss_with(ffn1_fp32_total_mb, ffn2_fp32_total_mb),
            fp32_ffn1_min_ms + fp32_ffn2_min_ms,
            full_ffn_ms(fp32_ffn1_min_ms, fp32_ffn2_min_ms),
            "lowest; exact current direct semantics",
            "baseline only: too much RSS",
        },
        {
            "mixed_s4_ffn1_fp32_ffn2",
            ffn1_s8_scales_total_mb,
            ffn2_fp32_total_mb,
            rss_with(ffn1_s8_scales_total_mb, ffn2_fp32_total_mb),
            s4_ffn1_4t_ms + fp32_ffn2_min_ms,
            full_ffn_ms(s4_ffn1_4t_ms, fp32_ffn2_min_ms),
            "moderate-low; quantizes layernorm FFN1 input, keeps high-tail FFN2 exact",
            "best D candidate: strict RSS projection with lower quality risk",
        },
        {
            "mixed_fp32_ffn1_s4_ffn2",
            ffn1_fp32_total_mb,
            ffn2_s8_scales_total_mb,
            rss_with(ffn1_fp32_total_mb, ffn2_s8_scales_total_mb),
            fp32_ffn1_min_ms + s4_ffn2_4t_ms,
            full_ffn_ms(fp32_ffn1_min_ms, s4_ffn2_4t_ms),
            "high; FFN2 activation quantization had mean_abs ~0.66-0.77",
            "not preferred unless quality gate surprisingly passes",
        },
        {
            "all_ffn_s4_u8",
            ffn1_s8_scales_total_mb,
            ffn2_s8_scales_total_mb,
            rss_with(ffn1_s8_scales_total_mb, ffn2_s8_scales_total_mb),
            s4_ffn1_4t_ms + s4_ffn2_4t_ms,
            full_ffn_ms(s4_ffn1_4t_ms, s4_ffn2_4t_ms),
            "highest; both FFN activation paths quantized",
            "best RSS, but quality risk too high for first integration",
        },
    };

    std::cout << "nemotron Candidate D mixed-tier projection\n";
    std::cout << "assumptions: direct ffn_predequant chunk RSS=" << direct_ffn_predequant_chunk_rss_mb
              << "MB, FFN fp32 raw=1536MB, s8+scales all-FFN raw~396MB\n";
    std::cout << std::left << std::setw(32) << "variant" << std::right << std::setw(10) << "rss_mb"
              << std::setw(14) << "ffn_pair_ms" << std::setw(18) << "24lyr_ffn_ms" << "  recommendation\n";
    for (const auto& variant : variants) {
        std::cout << std::left << std::setw(32) << variant.name << std::right << std::setw(10) << std::fixed
                  << std::setprecision(1) << variant.projected_rss_mb << std::setw(14) << std::setprecision(2)
                  << variant.ffn_pair_4t_ms << std::setw(18) << std::setprecision(1)
                  << variant.projected_24_layer_ffn_ms << "  " << variant.recommendation << "\n";
        std::cout << "  quality_risk: " << variant.quality_risk << "\n";
    }
    return 0;
}

}  // namespace

int main() {
    return main_impl();
}
