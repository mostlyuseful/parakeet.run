#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/stl/filesystem.h>

#include <algorithm>
#include <cblas.h>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <immintrin.h>
#include <limits>
#include <memory>
#include <optional>
#include <array>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <thread>
#include <unordered_set>
#include <vector>

#ifndef NEMOTRON_INT4_BLAS_BACKEND
#define NEMOTRON_INT4_BLAS_BACKEND "unknown"
#endif

namespace py = pybind11;
namespace fs = std::filesystem;

namespace {

struct TensorMeta {
    std::string name;
    std::string file;
    std::string numpy_dtype;
    std::vector<std::size_t> shape;
};

struct LinearMeta {
    std::string node_name;
    std::string weight_name;
    std::string scales_name;
    std::string zero_points_name;
    int bits = 0;
    int block_size = 0;
    int k = 0;
    int n = 0;
};

std::string read_text_file(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("failed to open text file: " + path.string());
    }
    return std::string(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
}

std::vector<std::uint8_t> read_binary_file(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) {
        throw std::runtime_error("failed to open binary file: " + path.string());
    }
    return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>());
}

std::vector<float> read_float32_file(const fs::path& path) {
    const auto bytes = read_binary_file(path);
    if (bytes.size() % sizeof(float) != 0) {
        throw std::runtime_error("float32 tensor byte size is not divisible by 4: " + path.string());
    }
    std::vector<float> values(bytes.size() / sizeof(float));
    std::copy(bytes.begin(), bytes.end(), reinterpret_cast<std::uint8_t*>(values.data()));
    return values;
}

void skip_ws(std::string_view text, std::size_t& pos) {
    while (pos < text.size() && std::isspace(static_cast<unsigned char>(text[pos])) != 0) {
        ++pos;
    }
}

std::size_t find_string_token(std::string_view text, std::string_view token, std::size_t start = 0) {
    const std::string quoted = "\"" + std::string(token) + "\"";
    const std::size_t found = text.find(quoted, start);
    if (found == std::string_view::npos) {
        throw std::runtime_error("manifest missing JSON key/string: " + std::string(token));
    }
    return found;
}

std::size_t value_start_after_key(std::string_view text, std::string_view key) {
    std::size_t pos = find_string_token(text, key);
    pos = text.find(':', pos);
    if (pos == std::string_view::npos) {
        throw std::runtime_error("manifest key has no value: " + std::string(key));
    }
    ++pos;
    skip_ws(text, pos);
    return pos;
}

std::string parse_json_string_at(std::string_view text, std::size_t pos) {
    if (pos >= text.size() || text[pos] != '"') {
        throw std::runtime_error("expected JSON string");
    }
    ++pos;
    std::string result;
    while (pos < text.size()) {
        const char value = text[pos++];
        if (value == '"') {
            return result;
        }
        if (value == '\\') {
            if (pos >= text.size()) {
                throw std::runtime_error("unterminated JSON escape");
            }
            const char escaped = text[pos++];
            switch (escaped) {
                case '"':
                case '\\':
                case '/':
                    result.push_back(escaped);
                    break;
                case 'b':
                    result.push_back('\b');
                    break;
                case 'f':
                    result.push_back('\f');
                    break;
                case 'n':
                    result.push_back('\n');
                    break;
                case 'r':
                    result.push_back('\r');
                    break;
                case 't':
                    result.push_back('\t');
                    break;
                default:
                    throw std::runtime_error("unsupported JSON escape in manifest string");
            }
        } else {
            result.push_back(value);
        }
    }
    throw std::runtime_error("unterminated JSON string");
}

std::string get_string_value(std::string_view object, std::string_view key, bool allow_null = false) {
    std::size_t pos = value_start_after_key(object, key);
    if (allow_null && object.substr(pos, 4) == "null") {
        return {};
    }
    return parse_json_string_at(object, pos);
}

int get_int_value(std::string_view object, std::string_view key, int default_value = 0) {
    std::size_t pos = 0;
    try {
        pos = value_start_after_key(object, key);
    } catch (const std::runtime_error&) {
        return default_value;
    }
    if (object.substr(pos, 4) == "null") {
        return default_value;
    }
    bool negative = false;
    if (object[pos] == '-') {
        negative = true;
        ++pos;
    }
    int value = 0;
    bool saw_digit = false;
    while (pos < object.size() && std::isdigit(static_cast<unsigned char>(object[pos])) != 0) {
        saw_digit = true;
        value = value * 10 + static_cast<int>(object[pos] - '0');
        ++pos;
    }
    if (!saw_digit) {
        throw std::runtime_error("expected integer manifest value for key: " + std::string(key));
    }
    return negative ? -value : value;
}

float get_float_value(std::string_view object, std::string_view key, float default_value = 0.0F) {
    std::size_t pos = 0;
    try {
        pos = value_start_after_key(object, key);
    } catch (const std::runtime_error&) {
        return default_value;
    }
    if (object.substr(pos, 4) == "null") {
        return default_value;
    }
    std::size_t end = pos;
    while (end < object.size()) {
        const char value = object[end];
        if ((value >= '0' && value <= '9') || value == '+' || value == '-' || value == '.' || value == 'e' || value == 'E') {
            ++end;
        } else {
            break;
        }
    }
    if (end == pos) {
        throw std::runtime_error("expected float manifest value for key: " + std::string(key));
    }
    return std::stof(std::string(object.substr(pos, end - pos)));
}

std::string_view extract_balanced(std::string_view text, std::size_t start, char open, char close) {
    if (start >= text.size() || text[start] != open) {
        throw std::runtime_error("expected balanced JSON region");
    }
    bool in_string = false;
    bool escaped = false;
    int depth = 0;
    for (std::size_t pos = start; pos < text.size(); ++pos) {
        const char value = text[pos];
        if (in_string) {
            if (escaped) {
                escaped = false;
            } else if (value == '\\') {
                escaped = true;
            } else if (value == '"') {
                in_string = false;
            }
            continue;
        }
        if (value == '"') {
            in_string = true;
        } else if (value == open) {
            ++depth;
        } else if (value == close) {
            --depth;
            if (depth == 0) {
                return text.substr(start, pos - start + 1);
            }
        }
    }
    throw std::runtime_error("unterminated balanced JSON region");
}

std::string_view get_array_value(std::string_view object, std::string_view key) {
    const std::size_t pos = value_start_after_key(object, key);
    return extract_balanced(object, pos, '[', ']');
}

std::string_view get_object_value(std::string_view object, std::string_view key) {
    const std::size_t pos = value_start_after_key(object, key);
    return extract_balanced(object, pos, '{', '}');
}

std::vector<std::string_view> split_top_level_objects(std::string_view array_text) {
    std::vector<std::string_view> result;
    std::size_t pos = 0;
    skip_ws(array_text, pos);
    if (pos >= array_text.size() || array_text[pos] != '[') {
        throw std::runtime_error("expected JSON array");
    }
    ++pos;
    while (pos < array_text.size()) {
        skip_ws(array_text, pos);
        if (pos < array_text.size() && array_text[pos] == ']') {
            return result;
        }
        const auto object = extract_balanced(array_text, pos, '{', '}');
        result.push_back(object);
        pos += object.size();
        skip_ws(array_text, pos);
        if (pos < array_text.size() && array_text[pos] == ',') {
            ++pos;
        }
    }
    throw std::runtime_error("unterminated JSON object array");
}

std::vector<std::string> parse_string_array(std::string_view object, std::string_view key) {
    const auto array_text = get_array_value(object, key);
    std::vector<std::string> values;
    std::size_t pos = 1;
    while (pos < array_text.size()) {
        skip_ws(array_text, pos);
        if (pos < array_text.size() && array_text[pos] == ']') {
            return values;
        }
        if (pos >= array_text.size() || array_text[pos] != '"') {
            throw std::runtime_error("expected JSON string in string array");
        }
        values.push_back(parse_json_string_at(array_text, pos));
        ++pos;
        bool escaped = false;
        while (pos < array_text.size()) {
            if (escaped) {
                escaped = false;
            } else if (array_text[pos] == '\\') {
                escaped = true;
            } else if (array_text[pos] == '"') {
                ++pos;
                break;
            }
            ++pos;
        }
        skip_ws(array_text, pos);
        if (pos < array_text.size() && array_text[pos] == ',') {
            ++pos;
        }
    }
    throw std::runtime_error("unterminated string array");
}

std::vector<std::size_t> parse_size_array(std::string_view object, std::string_view key) {
    const auto array_text = get_array_value(object, key);
    std::vector<std::size_t> values;
    std::size_t pos = 1;
    while (pos < array_text.size()) {
        skip_ws(array_text, pos);
        if (pos < array_text.size() && array_text[pos] == ']') {
            return values;
        }
        std::size_t value = 0;
        bool saw_digit = false;
        while (pos < array_text.size() && std::isdigit(static_cast<unsigned char>(array_text[pos])) != 0) {
            saw_digit = true;
            value = value * 10 + static_cast<std::size_t>(array_text[pos] - '0');
            ++pos;
        }
        if (!saw_digit) {
            throw std::runtime_error("expected unsigned integer in shape array");
        }
        values.push_back(value);
        skip_ws(array_text, pos);
        if (pos < array_text.size() && array_text[pos] == ',') {
            ++pos;
        }
    }
    throw std::runtime_error("unterminated shape array");
}

std::vector<int> parse_int_array_or(std::string_view object, std::string_view key, std::vector<int> default_value) {
    std::string_view array_text;
    try {
        array_text = get_array_value(object, key);
    } catch (const std::runtime_error&) {
        return default_value;
    }
    std::vector<int> values;
    std::size_t pos = 1;
    while (pos < array_text.size()) {
        skip_ws(array_text, pos);
        if (pos < array_text.size() && array_text[pos] == ']') {
            return values;
        }
        bool negative = false;
        if (array_text[pos] == '-') {
            negative = true;
            ++pos;
        }
        int value = 0;
        bool saw_digit = false;
        while (pos < array_text.size() && std::isdigit(static_cast<unsigned char>(array_text[pos])) != 0) {
            saw_digit = true;
            value = value * 10 + static_cast<int>(array_text[pos] - '0');
            ++pos;
        }
        if (!saw_digit) {
            throw std::runtime_error("expected integer in JSON integer array");
        }
        values.push_back(negative ? -value : value);
        skip_ws(array_text, pos);
        if (pos < array_text.size() && array_text[pos] == ',') {
            ++pos;
        }
    }
    throw std::runtime_error("unterminated integer array");
}

std::string_view find_graph_object(std::string_view manifest, std::string_view graph_label) {
    const auto graphs = get_array_value(manifest, "graphs");
    for (const auto graph : split_top_level_objects(graphs)) {
        if (get_string_value(graph, "label") == graph_label) {
            return graph;
        }
    }
    throw std::runtime_error("manifest graph label not found: " + std::string(graph_label));
}

std::string_view object_at_index(std::string_view array_text, std::size_t index) {
    const auto objects = split_top_level_objects(array_text);
    if (index >= objects.size()) {
        throw std::runtime_error("manifest object index out of range");
    }
    return objects[index];
}

TensorMeta find_tensor(std::string_view graph, const std::string& name) {
    const auto tensors = get_array_value(graph, "tensors");
    for (const auto tensor : split_top_level_objects(tensors)) {
        if (get_string_value(tensor, "name") == name) {
            return TensorMeta{
                .name = name,
                .file = get_string_value(tensor, "file"),
                .numpy_dtype = get_string_value(tensor, "numpy_dtype"),
                .shape = parse_size_array(tensor, "shape"),
            };
        }
    }
    throw std::runtime_error("manifest tensor not found: " + name);
}

std::size_t product(const std::vector<std::size_t>& values) {
    std::size_t result = 1;
    for (const std::size_t value : values) {
        result *= value;
    }
    return result;
}

std::vector<std::size_t> strides_for_shape(const std::vector<std::size_t>& shape) {
    std::vector<std::size_t> strides(shape.size(), 1);
    for (std::size_t index = shape.size(); index > 1; --index) {
        strides[index - 2] = strides[index - 1] * shape[index - 1];
    }
    return strides;
}

std::vector<std::size_t> unravel_index(std::size_t flat, const std::vector<std::size_t>& shape) {
    std::vector<std::size_t> index(shape.size(), 0);
    for (std::size_t axis = shape.size(); axis > 0; --axis) {
        const std::size_t dim = shape[axis - 1];
        index[axis - 1] = dim == 0 ? 0 : flat % dim;
        flat = dim == 0 ? 0 : flat / dim;
    }
    return index;
}

std::size_t ravel_index(const std::vector<std::size_t>& index, const std::vector<std::size_t>& strides) {
    std::size_t flat = 0;
    for (std::size_t axis = 0; axis < index.size(); ++axis) {
        flat += index[axis] * strides[axis];
    }
    return flat;
}

std::uint8_t low_high_nibble(std::uint8_t byte, std::size_t index) {
    return static_cast<std::uint8_t>((index % 2 == 0) ? (byte & 0x0F) : ((byte >> 4) & 0x0F));
}

std::string_view find_matmul_by_node_name(std::string_view graph, const std::string& node_name) {
    const auto matmuls = get_array_value(graph, "matmul_nbits");
    for (const auto matmul : split_top_level_objects(matmuls)) {
        if (get_string_value(matmul, "node_name") == node_name) {
            return matmul;
        }
    }
    throw std::runtime_error("manifest MatMulNBits node not found: " + node_name);
}

class Int4Linear {
  public:
    Int4Linear(fs::path artifact_dir, std::string graph_label, std::size_t matmul_index)
        : artifact_dir_(std::move(artifact_dir)), graph_label_(std::move(graph_label)) {
        const std::string manifest = read_text_file(artifact_dir_ / "manifest.json");
        const auto graph = find_graph_object(manifest, graph_label_);
        load_from_matmul(graph, object_at_index(get_array_value(graph, "matmul_nbits"), matmul_index));
    }

    Int4Linear(fs::path artifact_dir, std::string graph_label, const std::string& node_name)
        : artifact_dir_(std::move(artifact_dir)), graph_label_(std::move(graph_label)) {
        const std::string manifest = read_text_file(artifact_dir_ / "manifest.json");
        const auto graph = find_graph_object(manifest, graph_label_);
        load_from_matmul(graph, find_matmul_by_node_name(graph, node_name));
    }

    py::dict info() const {
        py::dict result;
        result["graph_label"] = graph_label_;
        result["node_name"] = meta_.node_name;
        result["weight"] = meta_.weight_name;
        result["scales"] = meta_.scales_name;
        result["zero_points"] = meta_.zero_points_name.empty() ? py::none() : py::cast(meta_.zero_points_name);
        result["bits"] = meta_.bits;
        result["block_size"] = meta_.block_size;
        result["k"] = meta_.k;
        result["n"] = meta_.n;
        result["blocks"] = blocks_;
        return result;
    }

    std::size_t input_size() const { return static_cast<std::size_t>(meta_.k); }

    std::size_t output_size() const { return static_cast<std::size_t>(meta_.n); }

    py::array_t<float> run(py::array_t<float, py::array::c_style | py::array::forcecast> input) const {
        const py::buffer_info input_info = input.request();
        if (input_info.ndim != 2) {
            throw std::runtime_error("input must be a rank-2 float32 array shaped [M, K]");
        }
        const auto rows = static_cast<std::size_t>(input_info.shape[0]);
        const auto cols = static_cast<std::size_t>(input_info.shape[1]);
        auto output = py::array_t<float>({rows, output_size()});
        const auto out_info = output.request();
        run_into(static_cast<const float*>(input_info.ptr), rows, cols, static_cast<float*>(out_info.ptr));
        return output;
    }

    void run_into(const float* input, std::size_t rows, std::size_t cols, float* output) const {
        if (cols != input_size()) {
            throw std::runtime_error("input K dimension does not match MatMulNBits metadata");
        }
        if (!dequant_.empty()) {
            // Fast path: use pre-dequantized float32 weights via BLAS.
            // dequant_ is laid out as [N, K] in row-major order.
            // We compute output = input @ dequant_.T using cblas_sgemm.
            if (rows > 0 && cols > 0 && output_size() > 0) {
                const int M = static_cast<int>(rows);
                const int N = static_cast<int>(output_size());
                const int K = static_cast<int>(cols);
                const float alpha = 1.0F;
                const float beta = 0.0F;
                // Row-major: A=input[M,K], B=dequant_[N,K], C=output[M,N]
                // B is transposed so we use CblasTrans.
                cblas_sgemm(
                    CblasRowMajor,
                    CblasNoTrans,
                    CblasTrans,
                    M, N, K,
                    alpha,
                    input, K,
                    dequant_.data(), K,
                    beta,
                    output, N);
            }
            return;
        }
        // On-the-fly dequantize to float32, then BLAS matmul.
        // Uses block-first iteration to avoid division/modulo in inner loop.
        const std::size_t N = output_size();
        const std::size_t K = cols;
        const auto BS = static_cast<std::size_t>(meta_.block_size);
        std::vector<float> w_dequant(N * K);
        for (std::size_t n = 0; n < N; ++n) {
            float* wrow = w_dequant.data() + n * K;
            const std::uint8_t* weight_base = weight_.data() + n * blocks_ * bytes_per_block_;
            for (std::size_t block = 0; block < blocks_; ++block) {
                const float scale = scales_[n * blocks_ + block];
                const float zp = static_cast<float>(zero_point(n, block));
                const std::uint8_t* block_data = weight_base + block * bytes_per_block_;
                const std::size_t k_start = block * BS;
                const std::size_t k_end = std::min(k_start + BS, K);
                for (std::size_t k = k_start; k < k_end; k += 2) {
                    const std::uint8_t byte = block_data[(k - k_start) / 2];
                    wrow[k] = (static_cast<float>(byte & 0x0F) - zp) * scale;
                    if (k + 1 < k_end) {
                        wrow[k + 1] = (static_cast<float>(byte >> 4) - zp) * scale;
                    }
                }
            }
        }
        if (rows > 0 && cols > 0 && output_size() > 0) {
            cblas_sgemm(
                CblasRowMajor,
                CblasNoTrans,
                CblasTrans,
                static_cast<int>(rows), static_cast<int>(N), static_cast<int>(K),
                1.0F,
                input, static_cast<int>(K),
                w_dequant.data(), static_cast<int>(K),
                0.0F,
                output, static_cast<int>(N));
        }
    }

  private:
    void load_from_matmul(std::string_view graph, std::string_view matmul) {
        meta_.node_name = get_string_value(matmul, "node_name");
        meta_.weight_name = get_string_value(matmul, "weight");
        meta_.scales_name = get_string_value(matmul, "scales");
        meta_.zero_points_name = get_string_value(matmul, "zero_points", true);
        meta_.bits = get_int_value(matmul, "bits");
        meta_.block_size = get_int_value(matmul, "block_size");
        meta_.k = get_int_value(matmul, "k");
        meta_.n = get_int_value(matmul, "n");
        if (meta_.bits != 4) {
            throw std::runtime_error("only int4 MatMulNBits tensors are supported");
        }
        if (meta_.k <= 0 || meta_.n <= 0 || meta_.block_size <= 0 || meta_.block_size % 2 != 0) {
            throw std::runtime_error("invalid MatMulNBits dimensions in manifest");
        }
        blocks_ = static_cast<std::size_t>((meta_.k + meta_.block_size - 1) / meta_.block_size);
        bytes_per_block_ = static_cast<std::size_t>(meta_.block_size / 2);

        const TensorMeta weight = find_tensor(graph, meta_.weight_name);
        const TensorMeta scales = find_tensor(graph, meta_.scales_name);
        weight_ = read_binary_file(artifact_dir_ / weight.file);
        scales_ = read_float32_file(artifact_dir_ / scales.file);
        if (product(weight.shape) != weight_.size()) {
            throw std::runtime_error("packed int4 weight byte size does not match manifest shape");
        }
        if (scales_.size() != output_size() * blocks_) {
            throw std::runtime_error("scale tensor shape does not match MatMulNBits dimensions");
        }
        const std::size_t expected_weight_bytes = output_size() * blocks_ * bytes_per_block_;
        if (weight_.size() != expected_weight_bytes) {
            throw std::runtime_error("packed int4 weight tensor has unexpected size");
        }
        if (!meta_.zero_points_name.empty()) {
            const TensorMeta zero_points = find_tensor(graph, meta_.zero_points_name);
            zero_points_ = read_binary_file(artifact_dir_ / zero_points.file);
        }
    }

    std::uint8_t zero_point(std::size_t n, std::size_t block) const {
        if (zero_points_.empty()) {
            // ORT int4 weight-only exports for the current Nemotron models omit zero-points.
            // Use a centered int4 default for this baseline primitive and keep it explicit in tests.
            return 8;
        }
        const std::size_t raw_index = n * blocks_ + block;
        if (zero_points_.size() == output_size() * blocks_) {
            return static_cast<std::uint8_t>(zero_points_[raw_index] & 0x0F);
        }
        const std::size_t packed_blocks = (blocks_ + 1) / 2;
        const std::size_t packed_index = n * packed_blocks + block / 2;
        if (packed_index >= zero_points_.size()) {
            throw std::runtime_error("zero-point tensor has unexpected size");
        }
        return low_high_nibble(zero_points_[packed_index], block);
    }

    fs::path artifact_dir_;
    std::string graph_label_;
    LinearMeta meta_;
    std::size_t blocks_ = 0;
    std::size_t bytes_per_block_ = 0;
    std::vector<std::uint8_t> weight_;
    std::vector<float> scales_;
    std::vector<std::uint8_t> zero_points_;
    std::vector<float> dequant_;

  public:
    void release_packed_storage() {
        weight_.clear();
        weight_.shrink_to_fit();
        scales_.clear();
        scales_.shrink_to_fit();
        zero_points_.clear();
        zero_points_.shrink_to_fit();
    }

    std::size_t packed_storage_bytes() const {
        return weight_.size() + scales_.size() * sizeof(float) + zero_points_.size();
    }

    std::size_t dequant_storage_bytes() const {
        return dequant_.size() * sizeof(float);
    }

    std::vector<float> take_dequantized_storage() {
        std::vector<float> out = std::move(dequant_);
        dequant_.clear();
        dequant_.shrink_to_fit();
        return out;
    }

    void precompute_dequantized() {
        dequant_.resize(output_size() * input_size());
        const auto K = input_size();
        const auto BS = static_cast<std::size_t>(meta_.block_size);
        for (std::size_t n = 0; n < output_size(); ++n) {
            float* wrow = dequant_.data() + n * K;
            const std::uint8_t* weight_base = weight_.data() + n * blocks_ * bytes_per_block_;
            for (std::size_t block = 0; block < blocks_; ++block) {
                const float scale = scales_[n * blocks_ + block];
                const float zp = static_cast<float>(zero_point(n, block));
                const std::uint8_t* block_data = weight_base + block * bytes_per_block_;
                const std::size_t k_start = block * BS;
                const std::size_t k_end = std::min(k_start + BS, K);
                for (std::size_t k = k_start; k < k_end; k += 2) {
                    const std::uint8_t byte = block_data[(k - k_start) / 2];
                    wrow[k] = (static_cast<float>(byte & 0x0F) - zp) * scale;
                    if (k + 1 < k_end) {
                        wrow[k + 1] = (static_cast<float>(byte >> 4) - zp) * scale;
                    }
                }
            }
        }
        // Free packed int4 data and quantization metadata to reclaim memory after dequantization.
        // Direct hybrid modes either use the fp32 weights or the packed fallback for each linear, never both.
        release_packed_storage();
    }
};

std::vector<float> read_float_tensor_by_name(const fs::path& artifact_dir, std::string_view graph, const std::string& name) {
    const TensorMeta tensor = find_tensor(graph, name);
    return read_float32_file(artifact_dir / tensor.file);
}

// Horizontal sum of the 8 floats in a 256-bit AVX vector.
inline float horizontal_sum_8(__m256 v) {
    alignas(32) float tmp[8];
    _mm256_store_ps(tmp, v);
    return tmp[0] + tmp[1] + tmp[2] + tmp[3] + tmp[4] + tmp[5] + tmp[6] + tmp[7];
}

class S4U8Linear {
  public:
    S4U8Linear(fs::path artifact_dir, std::string graph_label, const std::string& node_name)
        : artifact_dir_(std::move(artifact_dir)), graph_label_(std::move(graph_label)) {
        const std::string manifest = read_text_file(artifact_dir_ / "manifest.json");
        const auto graph = find_graph_object(manifest, graph_label_);
        load_from_matmul(graph, find_matmul_by_node_name(graph, node_name));
    }

    std::size_t input_size() const { return static_cast<std::size_t>(meta_.k); }
    std::size_t output_size() const { return static_cast<std::size_t>(meta_.n); }

    std::size_t storage_bytes() const {
        return packed_s8_.size() * sizeof(std::int8_t) + scales_.size() * sizeof(float)
            + block_sums_by_block_.size() * sizeof(std::int32_t);
    }

    void run_into(const float* input, std::size_t rows, std::size_t cols, float* output) const {
        if (cols != input_size()) {
            throw std::runtime_error("input K dimension does not match S4U8Linear metadata");
        }
        if (rows == 0 || cols == 0 || output_size() == 0) {
            return;
        }
        quantized_.resize(rows * cols);
        float min_value = input[0];
        float max_value = input[0];
        for (std::size_t i = 1; i < rows * cols; ++i) {
            min_value = std::min(min_value, input[i]);
            max_value = std::max(max_value, input[i]);
        }
        const float activation_scale = max_value > min_value ? (max_value - min_value) / 255.0F : 1.0F;
        int activation_zp = activation_scale != 0.0F ? static_cast<int>(std::lround(-min_value / activation_scale)) : 0;
        activation_zp = std::clamp(activation_zp, 0, 255);
        for (std::size_t i = 0; i < rows * cols; ++i) {
            const int q = static_cast<int>(std::lround(input[i] / activation_scale)) + activation_zp;
            quantized_[i] = static_cast<std::uint8_t>(std::clamp(q, 0, 255));
        }

        if (output_size() % n_block_cols_ != 0 || input_size() % meta_.block_size != 0) {
            throw std::runtime_error("S4U8Linear AVX2 path expects N multiple of 16 and K multiple of block_size");
        }
        const std::size_t n_blocks = output_size() / n_block_cols_;
        const __m256i zero = _mm256_setzero_si256();
        const __m256 scale_a = _mm256_set1_ps(activation_scale);
        const __m256 zp = _mm256_set1_ps(static_cast<float>(activation_zp));
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t nb = 0; nb < n_blocks; ++nb) {
                __m256 out_lo = _mm256_setzero_ps();
                __m256 out_hi = _mm256_setzero_ps();
                for (std::size_t block = 0; block < blocks_; ++block) {
                    __m256i acc_lo = zero;
                    __m256i acc_hi = zero;
                    const auto* packed_block = packed_s8_.data() + (block * n_blocks + nb) * k_pairs_per_block_ * 32;
                    const auto* activation_block = quantized_.data() + row * cols + block * static_cast<std::size_t>(meta_.block_size);
                    for (std::size_t kp = 0; kp < k_pairs_per_block_; ++kp) {
                        const auto a0 = static_cast<unsigned>(activation_block[kp * 2 + 0]);
                        const auto a1 = static_cast<unsigned>(activation_block[kp * 2 + 1]);
                        const __m256i avec = _mm256_set1_epi16(static_cast<short>((a1 << 8U) | a0));
                        const __m256i bvec = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(packed_block + kp * 32));
                        const __m256i prod16 = _mm256_maddubs_epi16(avec, bvec);
                        const __m128i lo16 = _mm256_castsi256_si128(prod16);
                        const __m128i hi16 = _mm256_extracti128_si256(prod16, 1);
                        acc_lo = _mm256_add_epi32(acc_lo, _mm256_cvtepi16_epi32(lo16));
                        acc_hi = _mm256_add_epi32(acc_hi, _mm256_cvtepi16_epi32(hi16));
                    }
                    alignas(32) float scale_buf[16];
                    for (std::size_t c = 0; c < n_block_cols_; ++c) {
                        scale_buf[c] = scales_[(nb * n_block_cols_ + c) * blocks_ + block];
                    }
                    const auto* sums = block_sums_by_block_.data() + block * output_size() + nb * n_block_cols_;
                    const __m256 centered_lo = _mm256_sub_ps(
                        _mm256_cvtepi32_ps(acc_lo),
                        _mm256_mul_ps(zp, _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sums + 0)))));
                    const __m256 centered_hi = _mm256_sub_ps(
                        _mm256_cvtepi32_ps(acc_hi),
                        _mm256_mul_ps(zp, _mm256_cvtepi32_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(sums + 8)))));
                    out_lo = _mm256_fmadd_ps(centered_lo, _mm256_mul_ps(scale_a, _mm256_load_ps(scale_buf + 0)), out_lo);
                    out_hi = _mm256_fmadd_ps(centered_hi, _mm256_mul_ps(scale_a, _mm256_load_ps(scale_buf + 8)), out_hi);
                }
                float* dst = output + row * output_size() + nb * n_block_cols_;
                _mm256_storeu_ps(dst + 0, out_lo);
                _mm256_storeu_ps(dst + 8, out_hi);
            }
        }
    }

    py::dict info() const {
        py::dict result;
        result["graph_label"] = graph_label_;
        result["node_name"] = meta_.node_name;
        result["k"] = meta_.k;
        result["n"] = meta_.n;
        result["block_size"] = meta_.block_size;
        result["kernel"] = "avx2_s4_u8_block_scaled";
        result["packed_s8_bytes"] = packed_s8_.size();
        return result;
    }

  private:
    void load_from_matmul(std::string_view graph, std::string_view matmul) {
        meta_.node_name = get_string_value(matmul, "node_name");
        meta_.weight_name = get_string_value(matmul, "weight");
        meta_.scales_name = get_string_value(matmul, "scales");
        meta_.zero_points_name = get_string_value(matmul, "zero_points", true);
        meta_.bits = get_int_value(matmul, "bits");
        meta_.block_size = get_int_value(matmul, "block_size");
        meta_.k = get_int_value(matmul, "k");
        meta_.n = get_int_value(matmul, "n");
        if (meta_.bits != 4 || meta_.block_size != 128 || !meta_.zero_points_name.empty()) {
            throw std::runtime_error("S4U8Linear currently supports centered int4 MatMulNBits with block_size=128 and no zero-points");
        }
        blocks_ = static_cast<std::size_t>((meta_.k + meta_.block_size - 1) / meta_.block_size);
        bytes_per_block_ = static_cast<std::size_t>(meta_.block_size / 2);
        k_pairs_per_block_ = bytes_per_block_;
        const TensorMeta weight = find_tensor(graph, meta_.weight_name);
        const TensorMeta scales = find_tensor(graph, meta_.scales_name);
        const auto packed_q4 = read_binary_file(artifact_dir_ / weight.file);
        scales_ = read_float32_file(artifact_dir_ / scales.file);
        if (packed_q4.size() != output_size() * blocks_ * bytes_per_block_ || scales_.size() != output_size() * blocks_) {
            throw std::runtime_error("S4U8Linear weight/scale size mismatch");
        }
        if (output_size() % n_block_cols_ != 0) {
            throw std::runtime_error("S4U8Linear expects output size multiple of 16");
        }
        const std::size_t n_blocks = output_size() / n_block_cols_;
        packed_s8_.assign(blocks_ * n_blocks * k_pairs_per_block_ * 32, 0);
        block_sums_by_block_.assign(blocks_ * output_size(), 0);
        auto code_at = [&](std::size_t n, std::size_t block, std::size_t k) -> std::int8_t {
            const std::uint8_t byte = packed_q4[(n * blocks_ + block) * bytes_per_block_ + k / 2];
            const int code = (k & 1U) != 0U ? (byte >> 4) : (byte & 0x0F);
            return static_cast<std::int8_t>(code - 8);
        };
        for (std::size_t block = 0; block < blocks_; ++block) {
            for (std::size_t n = 0; n < output_size(); ++n) {
                std::int32_t sum = 0;
                for (std::size_t k = 0; k < static_cast<std::size_t>(meta_.block_size); ++k) {
                    sum += static_cast<std::int32_t>(code_at(n, block, k));
                }
                block_sums_by_block_[block * output_size() + n] = sum;
            }
            for (std::size_t nb = 0; nb < n_blocks; ++nb) {
                auto* dst_block = packed_s8_.data() + (block * n_blocks + nb) * k_pairs_per_block_ * 32;
                const std::size_t col0 = nb * n_block_cols_;
                for (std::size_t kp = 0; kp < k_pairs_per_block_; ++kp) {
                    auto* dst = dst_block + kp * 32;
                    for (std::size_t c = 0; c < n_block_cols_; ++c) {
                        dst[c * 2 + 0] = code_at(col0 + c, block, kp * 2 + 0);
                        dst[c * 2 + 1] = code_at(col0 + c, block, kp * 2 + 1);
                    }
                }
            }
        }
    }

    fs::path artifact_dir_;
    std::string graph_label_;
    LinearMeta meta_;
    std::size_t blocks_ = 0;
    std::size_t bytes_per_block_ = 0;
    std::size_t k_pairs_per_block_ = 0;
    static constexpr std::size_t n_block_cols_ = 16;
    std::vector<std::int8_t> packed_s8_;
    std::vector<float> scales_;
    std::vector<std::int32_t> block_sums_by_block_;
    mutable std::vector<std::uint8_t> quantized_;
};

class Q4FusedLinear {
  public:
    Q4FusedLinear(fs::path artifact_dir, std::string graph_label, const std::string& node_name, int threads = 1)
        : artifact_dir_(std::move(artifact_dir)), graph_label_(std::move(graph_label)), threads_(std::max(1, threads)) {
        const std::string manifest = read_text_file(artifact_dir_ / "manifest.json");
        const auto graph = find_graph_object(manifest, graph_label_);
        load_from_matmul(graph, find_matmul_by_node_name(graph, node_name));
    }

    std::size_t input_size() const { return static_cast<std::size_t>(meta_.k); }
    std::size_t output_size() const { return static_cast<std::size_t>(meta_.n); }

    std::vector<std::uint32_t> packed_q4_u32() const {
        if (packed_q4_.size() % 4 != 0) {
            throw std::runtime_error("Q4FusedLinear packed byte count is not divisible by 4");
        }
        std::vector<std::uint32_t> packed(packed_q4_.size() / 4, 0);
        for (std::size_t i = 0; i < packed.size(); ++i) {
            packed[i] = static_cast<std::uint32_t>(packed_q4_[i * 4 + 0])
                | (static_cast<std::uint32_t>(packed_q4_[i * 4 + 1]) << 8)
                | (static_cast<std::uint32_t>(packed_q4_[i * 4 + 2]) << 16)
                | (static_cast<std::uint32_t>(packed_q4_[i * 4 + 3]) << 24);
        }
        return packed;
    }

    const std::vector<float>& scale_tiles() const { return scale_tiles_; }

    std::size_t storage_bytes() const {
        return packed_q4_.size() + scale_tiles_.size() * sizeof(float);
    }

    void run_into(const float* input, std::size_t rows, std::size_t cols, float* output) const {
        if (cols != input_size()) {
            throw std::runtime_error("input K dimension does not match Q4FusedLinear metadata");
        }
        if (rows == 0 || cols == 0 || output_size() == 0) {
            return;
        }
        const std::size_t n_blocks = output_size() / n_block_cols_;
        int threads = threads_;
        threads = std::max(1, std::min(threads, static_cast<int>(n_blocks)));
        if (threads == 1) {
            kernel_range(input, rows, 0, n_blocks, output);
            return;
        }
        std::vector<std::thread> workers;
        workers.reserve(static_cast<std::size_t>(threads));
        for (int t = 0; t < threads; ++t) {
            const std::size_t begin = (n_blocks * static_cast<std::size_t>(t)) / static_cast<std::size_t>(threads);
            const std::size_t end = (n_blocks * static_cast<std::size_t>(t + 1)) / static_cast<std::size_t>(threads);
            workers.emplace_back([&, begin, end]() { kernel_range(input, rows, begin, end, output); });
        }
        for (auto& worker : workers) {
            worker.join();
        }
    }

    py::dict info() const {
        py::dict result;
        result["graph_label"] = graph_label_;
        result["node_name"] = meta_.node_name;
        result["k"] = meta_.k;
        result["n"] = meta_.n;
        result["block_size"] = meta_.block_size;
        result["kernel"] = "avx2_q4_fused_dequant";
        result["threads"] = threads_;
        result["tiled_q4_bytes"] = packed_q4_.size();
        result["tiled_scale_bytes"] = scale_tiles_.size() * sizeof(float);
        return result;
    }

  private:
    void kernel_range(const float* input, std::size_t rows, std::size_t nb_begin, std::size_t nb_end, float* output) const {
        const __m128i mask4 = _mm_set1_epi8(0x0F);
        const __m256 eight = _mm256_set1_ps(8.0F);
        const std::size_t n_blocks = output_size() / n_block_cols_;
        for (std::size_t row = 0; row < rows; ++row) {
            for (std::size_t nb = nb_begin; nb < nb_end; ++nb) {
                __m256 out_lo = _mm256_setzero_ps();
                __m256 out_hi = _mm256_setzero_ps();
                for (std::size_t block = 0; block < blocks_; ++block) {
                    const auto* scale_tile = scale_tiles_.data() + (block * n_blocks + nb) * n_block_cols_;
                    const __m256 scale_lo = _mm256_loadu_ps(scale_tile + 0);
                    const __m256 scale_hi = _mm256_loadu_ps(scale_tile + 8);
                    const auto* q4_block = packed_q4_.data() + (block * n_blocks + nb) * k_pairs_per_block_ * n_block_cols_;
                    const auto* a_block = input + row * input_size() + block * static_cast<std::size_t>(meta_.block_size);
                    for (std::size_t kp = 0; kp < k_pairs_per_block_; ++kp) {
                        const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q4_block + kp * n_block_cols_));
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
                auto* dst = output + row * output_size() + nb * n_block_cols_;
                _mm256_storeu_ps(dst + 0, out_lo);
                _mm256_storeu_ps(dst + 8, out_hi);
            }
        }
    }

    void load_from_matmul(std::string_view graph, std::string_view matmul) {
        meta_.node_name = get_string_value(matmul, "node_name");
        meta_.weight_name = get_string_value(matmul, "weight");
        meta_.scales_name = get_string_value(matmul, "scales");
        meta_.zero_points_name = get_string_value(matmul, "zero_points", true);
        meta_.bits = get_int_value(matmul, "bits");
        meta_.block_size = get_int_value(matmul, "block_size");
        meta_.k = get_int_value(matmul, "k");
        meta_.n = get_int_value(matmul, "n");
        if (meta_.bits != 4 || meta_.block_size != 128 || !meta_.zero_points_name.empty()) {
            throw std::runtime_error("Q4FusedLinear supports centered int4 MatMulNBits with block_size=128 and no zero-points");
        }
        blocks_ = static_cast<std::size_t>((meta_.k + meta_.block_size - 1) / meta_.block_size);
        bytes_per_block_ = static_cast<std::size_t>(meta_.block_size / 2);
        k_pairs_per_block_ = bytes_per_block_;
        if (output_size() % n_block_cols_ != 0 || input_size() % static_cast<std::size_t>(meta_.block_size) != 0) {
            throw std::runtime_error("Q4FusedLinear expects N multiple of 16 and K multiple of block_size");
        }
        const TensorMeta weight = find_tensor(graph, meta_.weight_name);
        const TensorMeta scales = find_tensor(graph, meta_.scales_name);
        const auto q4 = read_binary_file(artifact_dir_ / weight.file);
        const auto scales_values = read_float32_file(artifact_dir_ / scales.file);
        if (q4.size() != output_size() * blocks_ * bytes_per_block_ || scales_values.size() != output_size() * blocks_) {
            throw std::runtime_error("Q4FusedLinear weight/scale size mismatch");
        }
        const std::size_t n_blocks = output_size() / n_block_cols_;
        packed_q4_.assign(blocks_ * n_blocks * k_pairs_per_block_ * n_block_cols_, 0);
        scale_tiles_.assign(blocks_ * n_blocks * n_block_cols_, 0.0F);
        auto q4_byte = [&](std::size_t n, std::size_t block, std::size_t kp) -> std::uint8_t {
            return q4[(n * blocks_ + block) * bytes_per_block_ + kp];
        };
        for (std::size_t block = 0; block < blocks_; ++block) {
            for (std::size_t nb = 0; nb < n_blocks; ++nb) {
                auto* dst = packed_q4_.data() + (block * n_blocks + nb) * k_pairs_per_block_ * n_block_cols_;
                auto* scale_dst = scale_tiles_.data() + (block * n_blocks + nb) * n_block_cols_;
                const std::size_t col0 = nb * n_block_cols_;
                for (std::size_t c = 0; c < n_block_cols_; ++c) {
                    scale_dst[c] = scales_values[(col0 + c) * blocks_ + block];
                }
                for (std::size_t kp = 0; kp < k_pairs_per_block_; ++kp) {
                    for (std::size_t c = 0; c < n_block_cols_; ++c) {
                        dst[kp * n_block_cols_ + c] = q4_byte(col0 + c, block, kp);
                    }
                }
            }
        }
    }

    fs::path artifact_dir_;
    std::string graph_label_;
    LinearMeta meta_;
    int threads_ = 1;
    std::size_t blocks_ = 0;
    std::size_t bytes_per_block_ = 0;
    std::size_t k_pairs_per_block_ = 0;
    static constexpr std::size_t n_block_cols_ = 16;
    std::vector<std::uint8_t> packed_q4_;
    std::vector<float> scale_tiles_;
};

class VulkanQ4FfnChain {
  public:
    VulkanQ4FfnChain(const Q4FusedLinear& linear1, const Q4FusedLinear& linear2) {
        auto& api = api_state();
        if (!api.available()) {
            throw std::runtime_error("Vulkan Q4 library is unavailable");
        }
        auto q1 = linear1.packed_q4_u32();
        auto q2 = linear2.packed_q4_u32();
        const auto& s1 = linear1.scale_tiles();
        const auto& s2 = linear2.scale_tiles();
        h1_ = api.create(q1.data(), static_cast<std::uint32_t>(q1.size()), s1.data(), static_cast<std::uint32_t>(s1.size()), static_cast<std::uint32_t>(linear1.input_size()), static_cast<std::uint32_t>(linear1.output_size()));
        h2_ = api.create(q2.data(), static_cast<std::uint32_t>(q2.size()), s2.data(), static_cast<std::uint32_t>(s2.size()), static_cast<std::uint32_t>(linear2.input_size()), static_cast<std::uint32_t>(linear2.output_size()));
        if (!h1_ || !h2_) {
            close();
            throw std::runtime_error("Vulkan Q4 chain create failed");
        }
        k_ = linear1.input_size();
        n_ = linear2.output_size();
    }

    VulkanQ4FfnChain(const VulkanQ4FfnChain&) = delete;
    VulkanQ4FfnChain& operator=(const VulkanQ4FfnChain&) = delete;
    ~VulkanQ4FfnChain() { close(); }

    void run_into(const float* input, std::size_t rows, std::size_t cols, float* output) const {
        if (cols != k_) throw std::runtime_error("VulkanQ4FfnChain input width mismatch");
        auto& api = api_state();
        void* first[1] = {h1_};
        void* second[1] = {h2_};
        const float* inputs[1] = {input};
        float* outputs[1] = {output};
        const int rc = api.run_chains_silu(first, second, inputs, static_cast<std::uint32_t>(rows), outputs, 1);
        if (rc != 0) throw std::runtime_error("VulkanQ4FfnChain run failed");
    }

    std::size_t output_size() const { return n_; }

    static bool enabled_by_env() {
        const char* value = std::getenv("PARAKEET_NEMOTRON_VULKAN");
        return value != nullptr && std::string_view(value) != "" && std::string_view(value) != "0";
    }

  private:
    struct Api {
        using CreateFn = void* (*)(const std::uint32_t*, std::uint32_t, const float*, std::uint32_t, std::uint32_t, std::uint32_t);
        using DestroyFn = void (*)(void*);
        using RunChainsSiluFn = int (*)(void**, void**, const float**, std::uint32_t, float**, std::uint32_t);
        void* lib = nullptr;
        CreateFn create = nullptr;
        DestroyFn destroy = nullptr;
        RunChainsSiluFn run_chains_silu = nullptr;
        bool attempted = false;
        bool available() {
            if (!attempted) load();
            return lib && create && destroy && run_chains_silu;
        }
        void load() {
            attempted = true;
            const char* env_path = std::getenv("PARAKEET_VULKAN_Q4_LIB");
            std::vector<std::string> paths;
            if (env_path && *env_path) paths.emplace_back(env_path);
            paths.emplace_back(".tmp/vulkan-q4-lib/libvulkan_q4_fused.so");
            for (const auto& path : paths) {
                lib = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
                if (lib) break;
            }
            if (!lib) return;
            create = reinterpret_cast<CreateFn>(dlsym(lib, "q4_fused_create"));
            destroy = reinterpret_cast<DestroyFn>(dlsym(lib, "q4_fused_destroy"));
            run_chains_silu = reinterpret_cast<RunChainsSiluFn>(dlsym(lib, "q4_fused_run_chains_silu"));
        }
    };

    static Api& api_state() {
        static Api api;
        return api;
    }

    void close() {
        auto& api = api_state();
        if (h1_ && api.destroy) api.destroy(h1_);
        if (h2_ && api.destroy) api.destroy(h2_);
        h1_ = nullptr;
        h2_ = nullptr;
    }

    mutable void* h1_ = nullptr;
    mutable void* h2_ = nullptr;
    std::size_t k_ = 0;
    std::size_t n_ = 0;
};

class FeedForwardResidualSlice {
  public:
    FeedForwardResidualSlice(
        fs::path artifact_dir,
        std::string graph_label,
        std::string layer_norm_weight,
        std::string layer_norm_bias,
        std::string linear1_node,
        std::string linear2_node,
        float residual_scale = 0.5F,
        float layer_norm_epsilon = 1.0e-5F)
        : artifact_dir_(std::move(artifact_dir)),
          graph_label_(std::move(graph_label)),
          layer_norm_weight_name_(std::move(layer_norm_weight)),
          layer_norm_bias_name_(std::move(layer_norm_bias)),
          linear1_(artifact_dir_, graph_label_, linear1_node),
          linear2_(artifact_dir_, graph_label_, linear2_node),
          residual_scale_(residual_scale),
          layer_norm_epsilon_(layer_norm_epsilon) {
        const std::string manifest = read_text_file(artifact_dir_ / "manifest.json");
        const auto graph = find_graph_object(manifest, graph_label_);
        layer_norm_weight_ = read_float_tensor_by_name(artifact_dir_, graph, layer_norm_weight_name_);
        layer_norm_bias_ = read_float_tensor_by_name(artifact_dir_, graph, layer_norm_bias_name_);
        if (layer_norm_weight_.size() != linear1_.input_size() || layer_norm_bias_.size() != linear1_.input_size()) {
            throw std::runtime_error("LayerNorm tensor sizes must match linear1 input size");
        }
        if (linear1_.output_size() != linear2_.input_size() || linear2_.output_size() != linear1_.input_size()) {
            throw std::runtime_error("feed-forward linears must form K -> hidden -> K residual slice");
        }
    }

    py::dict info() const {
        py::dict result;
        result["graph_label"] = graph_label_;
        result["layer_norm_weight"] = layer_norm_weight_name_;
        result["layer_norm_bias"] = layer_norm_bias_name_;
        result["linear1"] = linear1_.info();
        result["linear2"] = linear2_.info();
        result["residual_scale"] = residual_scale_;
        result["layer_norm_epsilon"] = layer_norm_epsilon_;
        result["scratch_buffers"] = 4;
        return result;
    }

    py::array_t<float> run(py::array_t<float, py::array::c_style | py::array::forcecast> input) const {
        const py::buffer_info input_info = input.request();
        if (input_info.ndim != 2) {
            throw std::runtime_error("input must be a rank-2 float32 array shaped [M, K]");
        }
        const auto rows = static_cast<std::size_t>(input_info.shape[0]);
        const auto cols = static_cast<std::size_t>(input_info.shape[1]);
        if (cols != linear1_.input_size()) {
            throw std::runtime_error("input K dimension does not match feed-forward slice metadata");
        }
        const auto* x = static_cast<const float*>(input_info.ptr);
        normalized_.resize(rows * cols);
        hidden_.resize(rows * linear1_.output_size());
        activated_.resize(rows * linear1_.output_size());
        projected_.resize(rows * cols);
        apply_layer_norm(x, rows, cols, normalized_.data());
        linear1_.run_into(normalized_.data(), rows, cols, hidden_.data());
        for (std::size_t index = 0; index < activated_.size(); ++index) {
            const float value = hidden_[index];
            activated_[index] = value / (1.0F + std::exp(-value));
        }
        linear2_.run_into(activated_.data(), rows, linear1_.output_size(), projected_.data());

        auto output = py::array_t<float>({rows, cols});
        const auto out_info = output.request();
        auto* y = static_cast<float*>(out_info.ptr);
        for (std::size_t index = 0; index < rows * cols; ++index) {
            y[index] = x[index] + residual_scale_ * projected_[index];
        }
        return output;
    }

  private:
    void apply_layer_norm(const float* input, std::size_t rows, std::size_t cols, float* output) const {
        for (std::size_t row = 0; row < rows; ++row) {
            const float* row_input = input + row * cols;
            float mean = 0.0F;
            for (std::size_t col = 0; col < cols; ++col) {
                mean += row_input[col];
            }
            mean /= static_cast<float>(cols);
            float variance = 0.0F;
            for (std::size_t col = 0; col < cols; ++col) {
                const float diff = row_input[col] - mean;
                variance += diff * diff;
            }
            variance /= static_cast<float>(cols);
            const float inv_std = 1.0F / std::sqrt(variance + layer_norm_epsilon_);
            for (std::size_t col = 0; col < cols; ++col) {
                output[row * cols + col] =
                    (row_input[col] - mean) * inv_std * layer_norm_weight_[col] + layer_norm_bias_[col];
            }
        }
    }

    fs::path artifact_dir_;
    std::string graph_label_;
    std::string layer_norm_weight_name_;
    std::string layer_norm_bias_name_;
    Int4Linear linear1_;
    Int4Linear linear2_;
    float residual_scale_ = 0.5F;
    float layer_norm_epsilon_ = 1.0e-5F;
    std::vector<float> layer_norm_weight_;
    std::vector<float> layer_norm_bias_;
    mutable std::vector<float> normalized_;
    mutable std::vector<float> hidden_;
    mutable std::vector<float> activated_;
    mutable std::vector<float> projected_;
};

py::array_t<float> linear_from_artifact(
    const std::string& artifact_dir,
    py::array_t<float, py::array::c_style | py::array::forcecast> input,
    const std::string& graph_label,
    std::size_t matmul_index) {
    return Int4Linear(fs::path(artifact_dir), graph_label, matmul_index).run(input);
}

py::array_t<float> feed_forward_residual_from_artifact(
    const std::string& artifact_dir,
    py::array_t<float, py::array::c_style | py::array::forcecast> input,
    const std::string& graph_label,
    const std::string& layer_norm_weight,
    const std::string& layer_norm_bias,
    const std::string& linear1_node,
    const std::string& linear2_node,
    float residual_scale,
    float layer_norm_epsilon) {
    return FeedForwardResidualSlice(
               fs::path(artifact_dir), graph_label, layer_norm_weight, layer_norm_bias, linear1_node, linear2_node,
               residual_scale, layer_norm_epsilon)
        .run(input);
}

struct PlanTensor {
    std::size_t rows = 1;
    std::size_t cols = 1;
    std::vector<std::size_t> shape;
    std::vector<float> values;

    bool is_scalar() const { return values.size() == 1; }

    const std::vector<std::size_t>& dims() const { return shape; }

    void set_shape(std::vector<std::size_t> dims) {
        shape = std::move(dims);
        if (shape.empty()) {
            rows = 1;
            cols = 1;
        } else if (shape.size() == 1) {
            rows = 1;
            cols = shape[0];
        } else {
            rows = shape[0];
            cols = shape[1];
        }
    }
};

PlanTensor make_plan_tensor_from_buffer(const py::buffer_info& info) {
    PlanTensor tensor;
    std::vector<std::size_t> shape;
    shape.reserve(static_cast<std::size_t>(info.ndim));
    std::size_t count = 1;
    for (const auto dim : info.shape) {
        shape.push_back(static_cast<std::size_t>(dim));
        count *= static_cast<std::size_t>(dim);
    }
    tensor.set_shape(std::move(shape));
    const auto* data = static_cast<const float*>(info.ptr);
    tensor.values.assign(data, data + count);
    return tensor;
}

PlanTensor load_numeric_plan_tensor(const fs::path& artifact_dir, std::string_view graph, const std::string& name) {
    const TensorMeta meta = find_tensor(graph, name);
    const auto bytes = read_binary_file(artifact_dir / meta.file);
    PlanTensor tensor;
    if (meta.numpy_dtype == "<f4") {
        if (bytes.size() % sizeof(float) != 0) {
            throw std::runtime_error("invalid float32 tensor byte size: " + name);
        }
        tensor.values.resize(bytes.size() / sizeof(float));
        std::copy(bytes.begin(), bytes.end(), reinterpret_cast<std::uint8_t*>(tensor.values.data()));
    } else if (meta.numpy_dtype == "<i8") {
        if (bytes.size() % sizeof(std::int64_t) != 0) {
            throw std::runtime_error("invalid int64 tensor byte size: " + name);
        }
        const auto* values = reinterpret_cast<const std::int64_t*>(bytes.data());
        tensor.values.reserve(bytes.size() / sizeof(std::int64_t));
        for (std::size_t index = 0; index < bytes.size() / sizeof(std::int64_t); ++index) {
            tensor.values.push_back(static_cast<float>(values[index]));
        }
    } else if (meta.numpy_dtype == "<i4") {
        if (bytes.size() % sizeof(std::int32_t) != 0) {
            throw std::runtime_error("invalid int32 tensor byte size: " + name);
        }
        const auto* values = reinterpret_cast<const std::int32_t*>(bytes.data());
        tensor.values.reserve(bytes.size() / sizeof(std::int32_t));
        for (std::size_t index = 0; index < bytes.size() / sizeof(std::int32_t); ++index) {
            tensor.values.push_back(static_cast<float>(values[index]));
        }
    } else if (meta.numpy_dtype == "|u1" || meta.numpy_dtype == "|b1") {
        tensor.values.reserve(bytes.size());
        for (const auto value : bytes) {
            tensor.values.push_back(static_cast<float>(value));
        }
    } else {
        throw std::runtime_error("plan executor only supports float32/int64/int32/uint8/bool materialized tensors for now: " + name);
    }
    tensor.set_shape(meta.shape);
    if (product(tensor.dims()) != tensor.values.size()) {
        throw std::runtime_error("tensor value count does not match manifest shape: " + name);
    }
    return tensor;
}

PlanTensor value_or_load_tensor(
    const std::unordered_map<std::string, PlanTensor>& values,
    const fs::path& artifact_dir,
    std::string_view graph,
    const std::string& name) {
    const auto found = values.find(name);
    if (found != values.end()) {
        return found->second;
    }
    return load_numeric_plan_tensor(artifact_dir, graph, name);
}

PlanTensor layer_norm_plan_tensor(
    const PlanTensor& input,
    const std::vector<float>& weight,
    const std::vector<float>& bias,
    float epsilon) {
    if (input.dims().empty()) {
        throw std::runtime_error("LayerNormalization input must have rank >= 1");
    }
    const std::size_t cols = input.dims().back();
    if (weight.size() != cols || bias.size() != cols) {
        throw std::runtime_error("LayerNormalization weight/bias size mismatch");
    }
    const std::size_t rows = input.values.size() / cols;
    PlanTensor output;
    output.set_shape(input.dims());
    output.values.resize(input.values.size());
    for (std::size_t row = 0; row < rows; ++row) {
        const float* row_input = input.values.data() + row * cols;
        float mean = 0.0F;
        for (std::size_t col = 0; col < cols; ++col) {
            mean += row_input[col];
        }
        mean /= static_cast<float>(cols);
        float variance = 0.0F;
        for (std::size_t col = 0; col < cols; ++col) {
            const float diff = row_input[col] - mean;
            variance += diff * diff;
        }
        variance /= static_cast<float>(cols);
        const float inv_std = 1.0F / std::sqrt(variance + epsilon);
        for (std::size_t col = 0; col < cols; ++col) {
            output.values[row * cols + col] = (row_input[col] - mean) * inv_std * weight[col] + bias[col];
        }
    }
    return output;
}

PlanTensor shape_plan_tensor(const PlanTensor& input) {
    PlanTensor output;
    output.set_shape({input.dims().size()});
    output.values.reserve(input.dims().size());
    for (const auto dim : input.dims()) {
        output.values.push_back(static_cast<float>(dim));
    }
    return output;
}

PlanTensor gather_plan_tensor(const PlanTensor& data, const PlanTensor& indices, int axis) {
    if (!indices.is_scalar()) {
        throw std::runtime_error("subset Gather supports scalar indices only");
    }
    const auto& data_shape = data.dims();
    if (data_shape.empty()) {
        throw std::runtime_error("Gather data must have rank >= 1");
    }
    if (axis < 0) {
        axis += static_cast<int>(data_shape.size());
    }
    if (axis < 0 || static_cast<std::size_t>(axis) >= data_shape.size()) {
        throw std::runtime_error("Gather axis out of range");
    }
    const auto axis_index = static_cast<std::size_t>(axis);
    auto index = static_cast<long>(indices.values[0]);
    if (index < 0) {
        index += static_cast<long>(data_shape[axis_index]);
    }
    if (index < 0 || index >= static_cast<long>(data_shape[axis_index])) {
        throw std::runtime_error("Gather index out of bounds");
    }
    std::vector<std::size_t> output_shape;
    output_shape.reserve(data_shape.size() - 1);
    for (std::size_t dim = 0; dim < data_shape.size(); ++dim) {
        if (dim != axis_index) {
            output_shape.push_back(data_shape[dim]);
        }
    }
    if (output_shape.empty()) {
        output_shape.push_back(1);
    }
    const auto input_strides = strides_for_shape(data_shape);
    PlanTensor output;
    output.set_shape(output_shape);
    output.values.resize(product(output_shape));
    for (std::size_t flat = 0; flat < output.values.size(); ++flat) {
        const auto out_index = unravel_index(flat, output_shape);
        std::vector<std::size_t> in_index(data_shape.size(), 0);
        std::size_t out_axis = 0;
        for (std::size_t dim = 0; dim < data_shape.size(); ++dim) {
            if (dim == axis_index) {
                in_index[dim] = static_cast<std::size_t>(index);
            } else {
                in_index[dim] = out_index[out_axis++];
            }
        }
        output.values[flat] = data.values[ravel_index(in_index, input_strides)];
    }
    return output;
}

PlanTensor concat_plan_tensors(const std::vector<PlanTensor>& inputs, int axis) {
    if (inputs.empty()) {
        throw std::runtime_error("Concat needs at least one input");
    }
    const auto& first_shape = inputs.front().dims();
    if (axis == 0 && std::all_of(inputs.begin(), inputs.end(), [](const PlanTensor& tensor) {
            return tensor.dims().empty() || tensor.dims().size() == 1 || tensor.values.size() == 1;
        })) {
        PlanTensor output;
        std::size_t size = 0;
        for (const auto& tensor : inputs) {
            size += tensor.values.size();
        }
        output.set_shape({size});
        output.values.reserve(size);
        for (const auto& tensor : inputs) {
            output.values.insert(output.values.end(), tensor.values.begin(), tensor.values.end());
        }
        return output;
    }
    if (first_shape.empty()) {
        throw std::runtime_error("Concat scalar inputs require axis 0");
    }
    if (axis < 0) {
        axis += static_cast<int>(first_shape.size());
    }
    if (axis < 0 || static_cast<std::size_t>(axis) >= first_shape.size()) {
        throw std::runtime_error("Concat axis out of range");
    }
    const std::size_t concat_axis = static_cast<std::size_t>(axis);
    std::vector<std::size_t> output_shape = first_shape;
    output_shape[concat_axis] = 0;
    for (const auto& tensor : inputs) {
        if (tensor.dims().size() != first_shape.size()) {
            throw std::runtime_error("Concat rank mismatch");
        }
        for (std::size_t dim = 0; dim < first_shape.size(); ++dim) {
            if (dim != concat_axis && tensor.dims()[dim] != first_shape[dim]) {
                throw std::runtime_error("Concat non-axis dimension mismatch");
            }
        }
        output_shape[concat_axis] += tensor.dims()[concat_axis];
    }
    PlanTensor output;
    output.set_shape(output_shape);
    output.values.resize(product(output_shape));
    const auto output_strides = strides_for_shape(output_shape);
    std::size_t axis_offset = 0;
    for (const auto& tensor : inputs) {
        const auto input_strides = strides_for_shape(tensor.dims());
        for (std::size_t flat = 0; flat < tensor.values.size(); ++flat) {
            auto out_index = unravel_index(flat, tensor.dims());
            out_index[concat_axis] += axis_offset;
            output.values[ravel_index(out_index, output_strides)] = tensor.values[flat];
        }
        axis_offset += tensor.dims()[concat_axis];
    }
    return output;
}

PlanTensor reshape_plan_tensor(const PlanTensor& input, const PlanTensor& shape) {
    std::vector<int> dims;
    for (float value : shape.values) {
        dims.push_back(static_cast<int>(value));
    }
    if (dims.empty()) {
        throw std::runtime_error("Reshape needs at least one output dimension");
    }
    std::size_t known = 1;
    int infer_index = -1;
    for (std::size_t index = 0; index < dims.size(); ++index) {
        if (dims[index] == -1) {
            infer_index = static_cast<int>(index);
        } else if (dims[index] == 0 && index < input.dims().size()) {
            dims[index] = static_cast<int>(input.dims()[index]);
            known *= static_cast<std::size_t>(dims[index]);
        } else {
            known *= static_cast<std::size_t>(dims[index]);
        }
    }
    const std::size_t total = input.values.size();
    if (infer_index >= 0) {
        dims[static_cast<std::size_t>(infer_index)] = static_cast<int>(total / known);
    }
    PlanTensor output;
    std::vector<std::size_t> output_shape;
    output_shape.reserve(dims.size());
    for (const int dim : dims) {
        output_shape.push_back(static_cast<std::size_t>(dim));
    }
    output.values = input.values;
    output.set_shape(output_shape);
    if (product(output.dims()) != total) {
        throw std::runtime_error("Reshape element count mismatch");
    }
    return output;
}

PlanTensor transpose_plan_tensor(const PlanTensor& input, const std::vector<int>& perm) {
    const auto& input_shape = input.dims();
    std::vector<int> axes = perm;
    if (axes.empty()) {
        axes.resize(input_shape.size());
        for (std::size_t index = 0; index < input_shape.size(); ++index) {
            axes[index] = static_cast<int>(input_shape.size() - 1 - index);
        }
    }
    if (axes.size() != input_shape.size()) {
        throw std::runtime_error("Transpose perm rank mismatch");
    }
    std::vector<std::size_t> output_shape;
    output_shape.reserve(axes.size());
    for (int axis : axes) {
        if (axis < 0) {
            axis += static_cast<int>(input_shape.size());
        }
        if (axis < 0 || static_cast<std::size_t>(axis) >= input_shape.size()) {
            throw std::runtime_error("Transpose axis out of range");
        }
        output_shape.push_back(input_shape[static_cast<std::size_t>(axis)]);
    }
    const auto input_strides = strides_for_shape(input_shape);
    PlanTensor output;
    output.set_shape(output_shape);
    output.values.resize(input.values.size());
    for (std::size_t flat = 0; flat < output.values.size(); ++flat) {
        const auto out_index = unravel_index(flat, output_shape);
        std::vector<std::size_t> in_index(input_shape.size(), 0);
        for (std::size_t out_axis = 0; out_axis < axes.size(); ++out_axis) {
            int in_axis = axes[out_axis];
            if (in_axis < 0) {
                in_axis += static_cast<int>(input_shape.size());
            }
            in_index[static_cast<std::size_t>(in_axis)] = out_index[out_axis];
        }
        output.values[flat] = input.values[ravel_index(in_index, input_strides)];
    }
    return output;
}

PlanTensor squeeze_plan_tensor(const PlanTensor& input, const PlanTensor* axes_tensor) {
    std::vector<int> axes;
    if (axes_tensor != nullptr) {
        for (const float value : axes_tensor->values) {
            int axis = static_cast<int>(value);
            if (axis < 0) {
                axis += static_cast<int>(input.dims().size());
            }
            axes.push_back(axis);
        }
    }
    std::vector<std::size_t> output_shape;
    for (std::size_t axis = 0; axis < input.dims().size(); ++axis) {
        const bool selected = axes.empty() ? input.dims()[axis] == 1
                                          : std::find(axes.begin(), axes.end(), static_cast<int>(axis)) != axes.end();
        if (!selected) {
            output_shape.push_back(input.dims()[axis]);
        } else if (input.dims()[axis] != 1) {
            throw std::runtime_error("Squeeze selected a non-unit dimension");
        }
    }
    PlanTensor output = input;
    output.set_shape(output_shape.empty() ? std::vector<std::size_t>{1} : output_shape);
    return output;
}

PlanTensor unsqueeze_plan_tensor(const PlanTensor& input, const PlanTensor& axes_tensor) {
    std::vector<int> axes;
    for (const float value : axes_tensor.values) {
        int axis = static_cast<int>(value);
        if (axis < 0) {
            axis += static_cast<int>(input.dims().size()) + 1;
        }
        axes.push_back(axis);
    }
    std::sort(axes.begin(), axes.end());
    std::vector<std::size_t> output_shape = input.dims();
    for (const int axis : axes) {
        if (axis < 0 || static_cast<std::size_t>(axis) > output_shape.size()) {
            throw std::runtime_error("Unsqueeze axis out of range");
        }
        output_shape.insert(output_shape.begin() + axis, 1);
    }
    PlanTensor output = input;
    output.set_shape(output_shape);
    return output;
}

PlanTensor slice_plan_tensor(
    const PlanTensor& input,
    const PlanTensor& starts,
    const PlanTensor& ends,
    const PlanTensor* axes,
    const PlanTensor* steps) {
    const auto& shape = input.dims();
    if (shape.empty()) {
        throw std::runtime_error("Slice input must have rank >= 1");
    }
    std::vector<long> start(shape.size(), 0);
    std::vector<long> end;
    std::vector<long> step(shape.size(), 1);
    end.reserve(shape.size());
    for (const auto dim : shape) {
        end.push_back(static_cast<long>(dim));
    }
    auto to_index = [](float value) -> long {
        if (value > 1.0e12F) {
            return std::numeric_limits<long>::max() / 4;
        }
        if (value < -1.0e12F) {
            return std::numeric_limits<long>::min() / 4;
        }
        return static_cast<long>(value);
    };
    for (std::size_t index = 0; index < starts.values.size(); ++index) {
        int axis = axes == nullptr ? static_cast<int>(index) : static_cast<int>(axes->values[index]);
        if (axis < 0) {
            axis += static_cast<int>(shape.size());
        }
        if (axis < 0 || static_cast<std::size_t>(axis) >= shape.size()) {
            throw std::runtime_error("Slice axis out of range");
        }
        const auto axis_index = static_cast<std::size_t>(axis);
        start[axis_index] = to_index(starts.values[index]);
        end[axis_index] = to_index(ends.values[index]);
        if (steps != nullptr && index < steps->values.size()) {
            step[axis_index] = to_index(steps->values[index]);
        }
        if (step[axis_index] == 0) {
            throw std::runtime_error("Slice step cannot be zero");
        }
    }
    std::vector<std::vector<std::size_t>> selected(shape.size());
    for (std::size_t axis = 0; axis < shape.size(); ++axis) {
        const long dim = static_cast<long>(shape[axis]);
        long s = start[axis];
        long e = end[axis];
        const long st = step[axis];
        if (st > 0) {
            if (s < 0) {
                s += dim;
            }
            if (e < 0) {
                e += dim;
            }
            s = std::min(std::max(s, 0L), dim);
            e = std::min(std::max(e, 0L), dim);
            for (long value = s; value < e; value += st) {
                selected[axis].push_back(static_cast<std::size_t>(value));
            }
        } else {
            if (s < 0) {
                s += dim;
            }
            if (e < -dim) {
                e = -1;
            } else if (e < 0) {
                e += dim;
            }
            s = std::min(std::max(s, -1L), dim - 1);
            e = std::min(std::max(e, -1L), dim - 1);
            for (long value = s; value > e; value += st) {
                selected[axis].push_back(static_cast<std::size_t>(value));
            }
        }
    }
    std::vector<std::size_t> output_shape;
    output_shape.reserve(shape.size());
    for (const auto& axis_indices : selected) {
        output_shape.push_back(axis_indices.size());
    }
    const auto input_strides = strides_for_shape(shape);
    PlanTensor output;
    output.set_shape(output_shape);
    output.values.resize(product(output_shape));
    for (std::size_t flat = 0; flat < output.values.size(); ++flat) {
        const auto out_index = unravel_index(flat, output_shape);
        std::vector<std::size_t> in_index(shape.size(), 0);
        for (std::size_t axis = 0; axis < shape.size(); ++axis) {
            in_index[axis] = selected[axis][out_index[axis]];
        }
        output.values[flat] = input.values[ravel_index(in_index, input_strides)];
    }
    return output;
}

PlanTensor expand_plan_tensor(const PlanTensor& input, const PlanTensor& shape) {
    if (shape.values.empty()) {
        return input;
    }
    std::vector<std::size_t> output_shape;
    output_shape.reserve(shape.values.size());
    for (const float value : shape.values) {
        output_shape.push_back(static_cast<std::size_t>(value));
    }
    const auto& input_shape = input.dims();
    if (input_shape.size() > output_shape.size()) {
        throw std::runtime_error("Expand target rank is smaller than input rank");
    }
    const std::size_t offset = output_shape.size() - input_shape.size();
    for (std::size_t axis = 0; axis < input_shape.size(); ++axis) {
        const std::size_t out_axis = axis + offset;
        if (input_shape[axis] != 1 && output_shape[out_axis] == 1) {
            output_shape[out_axis] = input_shape[axis];
        }
    }
    const auto input_strides = strides_for_shape(input_shape);
    PlanTensor output;
    output.set_shape(output_shape);
    output.values.resize(product(output_shape));
    for (std::size_t flat = 0; flat < output.values.size(); ++flat) {
        const auto out_index = unravel_index(flat, output_shape);
        std::vector<std::size_t> in_index(input_shape.size(), 0);
        for (std::size_t axis = 0; axis < input_shape.size(); ++axis) {
            const std::size_t out_axis = axis + offset;
            if (input_shape[axis] != 1 && input_shape[axis] != output_shape[out_axis]) {
                throw std::runtime_error("Expand shape is not broadcast-compatible");
            }
            in_index[axis] = input_shape[axis] == 1 ? 0 : out_index[out_axis];
        }
        output.values[flat] = input.values[ravel_index(in_index, input_strides)];
    }
    return output;
}

PlanTensor tile_plan_tensor(const PlanTensor& input, const PlanTensor& repeats) {
    std::vector<std::size_t> repeat_values;
    repeat_values.reserve(repeats.values.size());
    for (const float value : repeats.values) {
        repeat_values.push_back(static_cast<std::size_t>(value));
    }
    if (repeat_values.size() != input.dims().size()) {
        throw std::runtime_error("Tile repeat rank mismatch");
    }
    std::vector<std::size_t> output_shape = input.dims();
    for (std::size_t axis = 0; axis < output_shape.size(); ++axis) {
        output_shape[axis] *= repeat_values[axis];
    }
    const auto input_strides = strides_for_shape(input.dims());
    PlanTensor output;
    output.set_shape(output_shape);
    output.values.resize(product(output_shape));
    for (std::size_t flat = 0; flat < output.values.size(); ++flat) {
        auto in_index = unravel_index(flat, output_shape);
        for (std::size_t axis = 0; axis < in_index.size(); ++axis) {
            in_index[axis] %= input.dims()[axis];
        }
        output.values[flat] = input.values[ravel_index(in_index, input_strides)];
    }
    return output;
}

PlanTensor matmul_plan_tensor(const PlanTensor& lhs, const PlanTensor& rhs) {
    const auto& lhs_shape = lhs.dims();
    const auto& rhs_shape = rhs.dims();
    if (lhs_shape.size() < 2 || rhs_shape.size() < 2) {
        throw std::runtime_error("MatMul requires rank >= 2 inputs");
    }
    const std::size_t lhs_batch_rank = lhs_shape.size() - 2;
    const std::size_t rhs_batch_rank = rhs_shape.size() - 2;
    const std::size_t batch_rank = std::max(lhs_batch_rank, rhs_batch_rank);
    const std::size_t m = lhs_shape[lhs_shape.size() - 2];
    const std::size_t k = lhs_shape[lhs_shape.size() - 1];
    const std::size_t rhs_k = rhs_shape[rhs_shape.size() - 2];
    const std::size_t n = rhs_shape[rhs_shape.size() - 1];
    if (k != rhs_k) {
        throw std::runtime_error("MatMul shape mismatch");
    }
    std::vector<std::size_t> batch_shape(batch_rank, 1);
    for (std::size_t axis = 0; axis < batch_rank; ++axis) {
        const std::size_t lhs_dim = axis + lhs_batch_rank < batch_rank ? 1 : lhs_shape[axis + lhs_batch_rank - batch_rank];
        const std::size_t rhs_dim = axis + rhs_batch_rank < batch_rank ? 1 : rhs_shape[axis + rhs_batch_rank - batch_rank];
        if (lhs_dim != rhs_dim && lhs_dim != 1 && rhs_dim != 1) {
            throw std::runtime_error("MatMul batch shape mismatch");
        }
        batch_shape[axis] = std::max(lhs_dim, rhs_dim);
    }
    std::vector<std::size_t> output_shape = batch_shape;
    output_shape.push_back(m);
    output_shape.push_back(n);
    const auto lhs_strides = strides_for_shape(lhs_shape);
    const auto rhs_strides = strides_for_shape(rhs_shape);
    const auto output_strides = strides_for_shape(output_shape);
    PlanTensor output;
    output.set_shape(output_shape);
    output.values.assign(product(output_shape), 0.0F);
    const std::size_t batch_count = product(batch_shape);
    for (std::size_t batch_flat = 0; batch_flat < batch_count; ++batch_flat) {
        const auto batch_index = unravel_index(batch_flat, batch_shape);
        std::vector<std::size_t> lhs_prefix(lhs_batch_rank, 0);
        std::vector<std::size_t> rhs_prefix(rhs_batch_rank, 0);
        for (std::size_t axis = 0; axis < lhs_batch_rank; ++axis) {
            const std::size_t out_axis = axis + batch_rank - lhs_batch_rank;
            lhs_prefix[axis] = lhs_shape[axis] == 1 ? 0 : batch_index[out_axis];
        }
        for (std::size_t axis = 0; axis < rhs_batch_rank; ++axis) {
            const std::size_t out_axis = axis + batch_rank - rhs_batch_rank;
            rhs_prefix[axis] = rhs_shape[axis] == 1 ? 0 : batch_index[out_axis];
        }
        for (std::size_t row = 0; row < m; ++row) {
            for (std::size_t col = 0; col < n; ++col) {
                float acc = 0.0F;
                for (std::size_t inner = 0; inner < k; ++inner) {
                    auto lhs_index = lhs_prefix;
                    lhs_index.push_back(row);
                    lhs_index.push_back(inner);
                    auto rhs_index = rhs_prefix;
                    rhs_index.push_back(inner);
                    rhs_index.push_back(col);
                    acc += lhs.values[ravel_index(lhs_index, lhs_strides)] * rhs.values[ravel_index(rhs_index, rhs_strides)];
                }
                std::vector<std::size_t> out_index = batch_index;
                out_index.push_back(row);
                out_index.push_back(col);
                output.values[ravel_index(out_index, output_strides)] = acc;
            }
        }
    }
    return output;
}

PlanTensor softmax_plan_tensor(const PlanTensor& input) {
    if (input.dims().empty()) {
        PlanTensor output = input;
        output.values = {1.0F};
        return output;
    }
    PlanTensor output = input;
    const std::size_t cols = input.dims().back();
    if (cols == 0 || input.values.size() % cols != 0) {
        throw std::runtime_error("Softmax last dimension does not divide tensor size");
    }
    const std::size_t rows = input.values.size() / cols;
    for (std::size_t row = 0; row < rows; ++row) {
        float max_value = -std::numeric_limits<float>::infinity();
        const std::size_t base = row * cols;
        for (std::size_t col = 0; col < cols; ++col) {
            max_value = std::max(max_value, input.values[base + col]);
        }
        float sum = 0.0F;
        for (std::size_t col = 0; col < cols; ++col) {
            const float value = std::exp(input.values[base + col] - max_value);
            output.values[base + col] = value;
            sum += value;
        }
        for (std::size_t col = 0; col < cols; ++col) {
            output.values[base + col] /= sum;
        }
    }
    return output;
}

std::vector<PlanTensor> split_plan_tensor(const PlanTensor& input, std::size_t parts, int axis) {
    if (parts == 0) {
        throw std::runtime_error("Split needs at least one output");
    }
    const auto& input_shape = input.dims();
    if (input_shape.empty()) {
        throw std::runtime_error("Split input must have rank >= 1");
    }
    if (axis < 0) {
        axis += static_cast<int>(input_shape.size());
    }
    if (axis < 0 || static_cast<std::size_t>(axis) >= input_shape.size()) {
        throw std::runtime_error("Split axis out of range");
    }
    const auto split_axis = static_cast<std::size_t>(axis);
    if (input_shape[split_axis] % parts != 0) {
        throw std::runtime_error("Split axis is not divisible by output count");
    }
    const std::size_t part_width = input_shape[split_axis] / parts;
    const auto input_strides = strides_for_shape(input_shape);
    std::vector<PlanTensor> outputs;
    outputs.reserve(parts);
    for (std::size_t part = 0; part < parts; ++part) {
        std::vector<std::size_t> output_shape = input_shape;
        output_shape[split_axis] = part_width;
        PlanTensor output;
        output.set_shape(output_shape);
        output.values.resize(product(output_shape));
        for (std::size_t flat = 0; flat < output.values.size(); ++flat) {
            auto in_index = unravel_index(flat, output_shape);
            in_index[split_axis] += part * part_width;
            output.values[flat] = input.values[ravel_index(in_index, input_strides)];
        }
        outputs.push_back(std::move(output));
    }
    return outputs;
}

PlanTensor pad_plan_tensor(const PlanTensor& input, const PlanTensor& pads, float value) {
    const std::size_t rank = input.dims().size();
    if (pads.values.empty()) {
        return input;
    }
    if (pads.values.size() != rank * 2) {
        throw std::runtime_error("Pad expects 2 * rank pad values");
    }
    std::vector<std::size_t> before(rank, 0);
    std::vector<std::size_t> output_shape = input.dims();
    for (std::size_t axis = 0; axis < rank; ++axis) {
        before[axis] = static_cast<std::size_t>(pads.values[axis]);
        output_shape[axis] += before[axis] + static_cast<std::size_t>(pads.values[axis + rank]);
    }
    const auto output_strides = strides_for_shape(output_shape);
    PlanTensor output;
    output.set_shape(output_shape);
    output.values.assign(product(output_shape), value);
    for (std::size_t flat = 0; flat < input.values.size(); ++flat) {
        auto out_index = unravel_index(flat, input.dims());
        for (std::size_t axis = 0; axis < rank; ++axis) {
            out_index[axis] += before[axis];
        }
        output.values[ravel_index(out_index, output_strides)] = input.values[flat];
    }
    return output;
}

PlanTensor conv_plan_tensor(
    const PlanTensor& input,
    const PlanTensor& weight,
    const PlanTensor* bias,
    int groups,
    const std::vector<int>& pads,
    const std::vector<int>& strides,
    const std::vector<int>& dilations) {
    if (groups <= 0) {
        throw std::runtime_error("Conv group must be positive");
    }
    const auto& input_shape = input.dims();
    const auto& weight_shape = weight.dims();
    if (input_shape.size() != 3 && input_shape.size() != 4) {
        throw std::runtime_error("plan Conv supports rank-3/rank-4 NCHW inputs");
    }
    if (weight_shape.size() != input_shape.size()) {
        throw std::runtime_error("plan Conv input/weight rank mismatch");
    }
    const std::size_t spatial_rank = input_shape.size() - 2;
    const std::size_t batch = input_shape[0];
    const std::size_t input_channels = input_shape[1];
    const std::size_t output_channels = weight_shape[0];
    const std::size_t channels_per_group = weight_shape[1];
    const std::size_t group_count = static_cast<std::size_t>(groups);
    if (input_channels != channels_per_group * group_count || output_channels % group_count != 0) {
        throw std::runtime_error("plan Conv group/channel mismatch");
    }
    if (bias != nullptr && !bias->values.empty() && bias->values.size() != output_channels) {
        throw std::runtime_error("plan Conv bias shape mismatch");
    }
    const int pad_begin_0 = pads.empty() ? 0 : pads[0];
    const int pad_begin_1 = pads.size() <= 1 ? 0 : pads[1];
    const int pad_end_0 = pads.size() <= spatial_rank ? 0 : pads[spatial_rank];
    const int pad_end_1 = pads.size() <= spatial_rank + 1 ? 0 : pads[spatial_rank + 1];
    const int stride_0 = strides.empty() ? 1 : strides[0];
    const int stride_1 = strides.size() <= 1 ? 1 : strides[1];
    const int dilation_0 = dilations.empty() ? 1 : dilations[0];
    const int dilation_1 = dilations.size() <= 1 ? 1 : dilations[1];
    const auto outputs_per_group = output_channels / group_count;

    PlanTensor output;
    if (spatial_rank == 1) {
        const std::size_t input_w = input_shape[2];
        const std::size_t kernel_w = weight_shape[2];
        const auto padded_w = input_w + static_cast<std::size_t>(pad_begin_0 + pad_end_0);
        const auto effective_w = static_cast<std::size_t>(dilation_0) * (kernel_w - 1) + 1;
        const auto output_w = (padded_w - effective_w) / static_cast<std::size_t>(stride_0) + 1;
        output.set_shape({batch, output_channels, output_w});
        output.values.assign(product(output.dims()), 0.0F);
        for (std::size_t n = 0; n < batch; ++n) {
            for (std::size_t oc = 0; oc < output_channels; ++oc) {
                const std::size_t group = oc / outputs_per_group;
                for (std::size_t ow = 0; ow < output_w; ++ow) {
                    float acc = bias == nullptr || bias->values.empty() ? 0.0F : bias->values[oc];
                    for (std::size_t icg = 0; icg < channels_per_group; ++icg) {
                        const std::size_t ic = group * channels_per_group + icg;
                        for (std::size_t kw = 0; kw < kernel_w; ++kw) {
                            const long iw = static_cast<long>(ow * static_cast<std::size_t>(stride_0) +
                                                               kw * static_cast<std::size_t>(dilation_0)) -
                                            pad_begin_0;
                            if (iw < 0 || iw >= static_cast<long>(input_w)) {
                                continue;
                            }
                            acc += input.values[(n * input_channels + ic) * input_w + static_cast<std::size_t>(iw)] *
                                   weight.values[(oc * channels_per_group + icg) * kernel_w + kw];
                        }
                    }
                    output.values[(n * output_channels + oc) * output_w + ow] = acc;
                }
            }
        }
        return output;
    }

    const std::size_t input_h = input_shape[2];
    const std::size_t input_w = input_shape[3];
    const std::size_t kernel_h = weight_shape[2];
    const std::size_t kernel_w = weight_shape[3];
    const auto padded_h = input_h + static_cast<std::size_t>(pad_begin_0 + pad_end_0);
    const auto padded_w = input_w + static_cast<std::size_t>(pad_begin_1 + pad_end_1);
    const auto effective_h = static_cast<std::size_t>(dilation_0) * (kernel_h - 1) + 1;
    const auto effective_w = static_cast<std::size_t>(dilation_1) * (kernel_w - 1) + 1;
    const auto output_h = (padded_h - effective_h) / static_cast<std::size_t>(stride_0) + 1;
    const auto output_w = (padded_w - effective_w) / static_cast<std::size_t>(stride_1) + 1;
    output.set_shape({batch, output_channels, output_h, output_w});
    output.values.assign(product(output.dims()), 0.0F);
    for (std::size_t n = 0; n < batch; ++n) {
        for (std::size_t oc = 0; oc < output_channels; ++oc) {
            const std::size_t group = oc / outputs_per_group;
            for (std::size_t oh = 0; oh < output_h; ++oh) {
                for (std::size_t ow = 0; ow < output_w; ++ow) {
                    float acc = bias == nullptr || bias->values.empty() ? 0.0F : bias->values[oc];
                    for (std::size_t icg = 0; icg < channels_per_group; ++icg) {
                        const std::size_t ic = group * channels_per_group + icg;
                        for (std::size_t kh = 0; kh < kernel_h; ++kh) {
                            const long ih = static_cast<long>(oh * static_cast<std::size_t>(stride_0) +
                                                               kh * static_cast<std::size_t>(dilation_0)) -
                                            pad_begin_0;
                            if (ih < 0 || ih >= static_cast<long>(input_h)) {
                                continue;
                            }
                            for (std::size_t kw = 0; kw < kernel_w; ++kw) {
                                const long iw = static_cast<long>(ow * static_cast<std::size_t>(stride_1) +
                                                                   kw * static_cast<std::size_t>(dilation_1)) -
                                                pad_begin_1;
                                if (iw < 0 || iw >= static_cast<long>(input_w)) {
                                    continue;
                                }
                                const auto input_index = ((n * input_channels + ic) * input_h +
                                                          static_cast<std::size_t>(ih)) *
                                                             input_w +
                                                         static_cast<std::size_t>(iw);
                                const auto weight_index = ((oc * channels_per_group + icg) * kernel_h + kh) *
                                                              kernel_w +
                                                          kw;
                                output.values[((n * output_channels + oc) * output_h + oh) * output_w + ow] +=
                                    input.values[input_index] * weight.values[weight_index];
                            }
                        }
                    }
                    output.values[((n * output_channels + oc) * output_h + oh) * output_w + ow] += acc;
                }
            }
        }
    }
    return output;
}

float binary_plan_value(float lhs, float rhs, const std::string& op_type) {
    if (op_type == "Add") {
        return lhs + rhs;
    }
    if (op_type == "Mul") {
        return lhs * rhs;
    }
    if (op_type == "Sub") {
        return lhs - rhs;
    }
    if (op_type == "Div") {
        return lhs / rhs;
    }
    if (op_type == "Equal") {
        return lhs == rhs ? 1.0F : 0.0F;
    }
    if (op_type == "Less") {
        return lhs < rhs ? 1.0F : 0.0F;
    }
    if (op_type == "LessOrEqual") {
        return lhs <= rhs ? 1.0F : 0.0F;
    }
    if (op_type == "GreaterOrEqual") {
        return lhs >= rhs ? 1.0F : 0.0F;
    }
    if (op_type == "And") {
        return (lhs != 0.0F && rhs != 0.0F) ? 1.0F : 0.0F;
    }
    throw std::runtime_error("unsupported binary op in plan executor: " + op_type);
}

PlanTensor unary_plan_tensor(const PlanTensor& input, const std::string& op_type) {
    PlanTensor output = input;
    for (float& value : output.values) {
        if (op_type == "Neg") {
            value = -value;
        } else if (op_type == "Relu") {
            value = std::max(value, 0.0F);
        } else if (op_type == "Not") {
            value = value == 0.0F ? 1.0F : 0.0F;
        } else {
            throw std::runtime_error("unsupported unary op in plan executor: " + op_type);
        }
    }
    return output;
}

PlanTensor binary_plan_tensor(const PlanTensor& lhs, const PlanTensor& rhs, const std::string& op_type) {
    const auto& lhs_shape = lhs.dims();
    const auto& rhs_shape = rhs.dims();
    const std::size_t rank = std::max(lhs_shape.size(), rhs_shape.size());
    std::vector<std::size_t> output_shape(rank, 1);
    for (std::size_t axis = 0; axis < rank; ++axis) {
        const std::size_t lhs_axis = axis + lhs_shape.size() < rank ? 1 : lhs_shape[axis + lhs_shape.size() - rank];
        const std::size_t rhs_axis = axis + rhs_shape.size() < rank ? 1 : rhs_shape[axis + rhs_shape.size() - rank];
        if (lhs_axis != rhs_axis && lhs_axis != 1 && rhs_axis != 1) {
            throw std::runtime_error(op_type + " shape mismatch in plan executor");
        }
        output_shape[axis] = std::max(lhs_axis, rhs_axis);
    }
    const auto lhs_strides = strides_for_shape(lhs_shape);
    const auto rhs_strides = strides_for_shape(rhs_shape);
    PlanTensor output;
    output.set_shape(output_shape);
    output.values.resize(product(output_shape));
    for (std::size_t flat = 0; flat < output.values.size(); ++flat) {
        const auto out_index = unravel_index(flat, output_shape);
        std::vector<std::size_t> lhs_index(lhs_shape.size(), 0);
        std::vector<std::size_t> rhs_index(rhs_shape.size(), 0);
        for (std::size_t axis = 0; axis < lhs_shape.size(); ++axis) {
            const std::size_t out_axis = axis + rank - lhs_shape.size();
            lhs_index[axis] = lhs_shape[axis] == 1 ? 0 : out_index[out_axis];
        }
        for (std::size_t axis = 0; axis < rhs_shape.size(); ++axis) {
            const std::size_t out_axis = axis + rank - rhs_shape.size();
            rhs_index[axis] = rhs_shape[axis] == 1 ? 0 : out_index[out_axis];
        }
        const float lhs_value = lhs_shape.empty() ? lhs.values[0] : lhs.values[ravel_index(lhs_index, lhs_strides)];
        const float rhs_value = rhs_shape.empty() ? rhs.values[0] : rhs.values[ravel_index(rhs_index, rhs_strides)];
        output.values[flat] = binary_plan_value(lhs_value, rhs_value, op_type);
    }
    return output;
}

PlanTensor where_plan_tensor(const PlanTensor& condition, const PlanTensor& true_value, const PlanTensor& false_value) {
    const std::array<const PlanTensor*, 3> tensors{&condition, &true_value, &false_value};
    std::size_t rank = 0;
    for (const auto* tensor : tensors) {
        rank = std::max(rank, tensor->dims().size());
    }
    // First pass: compute output shape with singleton broadcasting.
    // When a dim > 1 and mismatches another dim > 1, trim the larger to the
    // smaller.  This handles Nemotron causal masks that extend to the max
    // cache buffer length while actual K/V may be shorter (e.g. step0).
    std::vector<std::size_t> output_shape(rank, 1);
    std::vector<std::vector<std::size_t>> trimmed(rank);
    for (const auto* tensor : tensors) {
        const auto& shape = tensor->dims();
        for (std::size_t axis = 0; axis < rank; ++axis) {
            const std::size_t dim = axis + shape.size() < rank ? 1 : shape[axis + shape.size() - rank];
            if (dim != output_shape[axis] && dim != 1 && output_shape[axis] != 1) {
                // Mismatch: keep the smaller dim and mark both for trimming.
                const std::size_t lo = std::min(dim, output_shape[axis]);
                output_shape[axis] = lo;
                trimmed[axis].push_back(dim);
            } else {
                output_shape[axis] = std::max(output_shape[axis], dim);
            }
        }
    }
    // Build a version of each tensor trimmed to output_shape (left-side trim).
    auto trim_to = [](const PlanTensor& t, const std::vector<std::size_t>& out_shape, std::size_t out_rank) -> PlanTensor {
        if (t.dims().empty()) return t;
        PlanTensor trimmed_t = t;
        auto new_shape = t.dims();
        for (std::size_t axis = 0; axis < t.dims().size(); ++axis) {
            const std::size_t out_axis = axis + out_rank - t.dims().size();
            if (new_shape[axis] > out_shape[out_axis] && out_shape[out_axis] != 1) {
                new_shape[axis] = out_shape[out_axis];
            }
        }
        if (new_shape == t.dims()) return trimmed_t;
        // Rebuild values by copying the right-most elements for each oversized axis.
        trimmed_t.set_shape(new_shape);
        trimmed_t.values.resize(product(new_shape));
        const auto old_strides = strides_for_shape(t.dims());
        const auto new_strides = strides_for_shape(new_shape);
        for (std::size_t flat = 0; flat < trimmed_t.values.size(); ++flat) {
            auto index = unravel_index(flat, new_shape);
            // Map new index to old index: for each trimmed axis, shift by (old_dim - new_dim) to keep right-most.
            std::vector<std::size_t> old_index(t.dims().size(), 0);
            for (std::size_t axis = 0; axis < t.dims().size(); ++axis) {
                const std::size_t offset = t.dims()[axis] - new_shape[axis];
                old_index[axis] = index[axis] + offset;
            }
            trimmed_t.values[flat] = t.values[ravel_index(old_index, old_strides)];
        }
        return trimmed_t;
    };
    const auto ct = trim_to(condition, output_shape, rank);
    const auto tt = trim_to(true_value, output_shape, rank);
    const auto ft = trim_to(false_value, output_shape, rank);
    PlanTensor output;
    output.set_shape(output_shape);
    output.values.resize(product(output_shape));
    const auto cond_strides = strides_for_shape(ct.dims());
    const auto true_strides = strides_for_shape(tt.dims());
    const auto false_strides = strides_for_shape(ft.dims());
    auto broadcast_offset = [&](const PlanTensor& tensor, const std::vector<std::size_t>& strides,
                                const std::vector<std::size_t>& out_index) -> std::size_t {
        if (tensor.dims().empty()) {
            return 0;
        }
        std::vector<std::size_t> index(tensor.dims().size(), 0);
        for (std::size_t axis = 0; axis < tensor.dims().size(); ++axis) {
            const std::size_t out_axis = axis + rank - tensor.dims().size();
            index[axis] = tensor.dims()[axis] == 1 ? 0 : out_index[out_axis];
        }
        return ravel_index(index, strides);
    };
    for (std::size_t flat = 0; flat < output.values.size(); ++flat) {
        const auto out_index = unravel_index(flat, output_shape);
        const float cond = ct.values[broadcast_offset(ct, cond_strides, out_index)];
        const float yes = tt.values[broadcast_offset(tt, true_strides, out_index)];
        const float no = ft.values[broadcast_offset(ft, false_strides, out_index)];
        output.values[flat] = cond != 0.0F ? yes : no;
    }
    return output;
}

PlanTensor clip_plan_tensor(const PlanTensor& input, const PlanTensor* min_value, const PlanTensor* max_value) {
    PlanTensor output = input;
    const float lo = min_value == nullptr ? -std::numeric_limits<float>::infinity() : min_value->values[0];
    const float hi = max_value == nullptr ? std::numeric_limits<float>::infinity() : max_value->values[0];
    for (float& value : output.values) {
        value = std::min(std::max(value, lo), hi);
    }
    return output;
}

PlanTensor constant_of_shape_plan_tensor(const PlanTensor& shape, float fill_value) {
    std::size_t count = 1;
    std::vector<std::size_t> dims;
    for (float value : shape.values) {
        dims.push_back(static_cast<std::size_t>(value));
        count *= dims.back();
    }
    PlanTensor output;
    output.set_shape(dims.empty() ? std::vector<std::size_t>{} : dims);
    output.values.assign(count, fill_value);
    return output;
}

PlanTensor range_plan_tensor(const PlanTensor& start, const PlanTensor& limit, const PlanTensor& delta) {
    PlanTensor output;
    const float step = delta.values[0];
    for (float value = start.values[0]; step > 0.0F ? value < limit.values[0] : value > limit.values[0]; value += step) {
        output.values.push_back(value);
    }
    output.set_shape({output.values.size()});
    return output;
}

std::unordered_set<std::string> required_values_for_outputs(
    const std::vector<std::string_view>& nodes,
    const std::vector<std::string>& requested_outputs,
    int max_nodes) {
    std::unordered_set<std::string> required(requested_outputs.begin(), requested_outputs.end());
    const std::size_t limit = max_nodes < 0 ? nodes.size() : std::min(nodes.size(), static_cast<std::size_t>(max_nodes));
    for (std::size_t reverse_index = limit; reverse_index > 0; --reverse_index) {
        const auto node = nodes[reverse_index - 1];
        const auto outputs = parse_string_array(node, "outputs");
        bool output_needed = false;
        for (const auto& output : outputs) {
            if (required.contains(output)) {
                output_needed = true;
                break;
            }
        }
        if (!output_needed) {
            continue;
        }
        for (const auto& input : parse_string_array(node, "inputs")) {
            if (!input.empty()) {
                required.insert(input);
            }
        }
    }
    return required;
}

struct PlanExecutorCaches {
    std::unordered_map<std::string, Int4Linear> linears;
    std::unordered_map<std::string, PlanTensor> constants;
};

Int4Linear resolve_linear(
    const fs::path& root,
    std::string_view graph,
    const std::string& graph_label,
    const std::string& node_name,
    PlanExecutorCaches* caches) {
    if (caches != nullptr) {
        const auto found = caches->linears.find(node_name);
        if (found != caches->linears.end()) {
            return found->second;
        }
        Int4Linear linear(root, graph_label, node_name);
        caches->linears.emplace(node_name, linear);
        return linear;
    }
    return Int4Linear(root, graph_label, node_name);
}

PlanTensor resolve_constant(
    const fs::path& root,
    std::string_view graph,
    const std::string& tensor_name,
    PlanExecutorCaches* caches) {
    if (caches != nullptr) {
        const auto found = caches->constants.find(tensor_name);
        if (found != caches->constants.end()) {
            return found->second;
        }
        PlanTensor tensor = load_numeric_plan_tensor(root, graph, tensor_name);
        caches->constants.emplace(tensor_name, tensor);
        return tensor;
    }
    return load_numeric_plan_tensor(root, graph, tensor_name);
}

std::unordered_map<std::string, PlanTensor> execute_plan_values(
    const fs::path& root,
    std::string_view graph,
    const std::string& graph_label,
    std::unordered_map<std::string, PlanTensor> values,
    const std::vector<std::string>& requested_outputs,
    int max_nodes,
    PlanExecutorCaches* caches) {
    const auto nodes = split_top_level_objects(get_array_value(graph, "nodes"));
    const auto required = required_values_for_outputs(nodes, requested_outputs, max_nodes);
    int visited_nodes = 0;
    for (const auto node : nodes) {
        if (max_nodes >= 0 && visited_nodes >= max_nodes) {
            break;
        }
        ++visited_nodes;
        const std::string op_type = get_string_value(node, "op_type");
        const std::string node_name = get_string_value(node, "name");
        const auto inputs = parse_string_array(node, "inputs");
        const auto outputs = parse_string_array(node, "outputs");
        if (outputs.empty()) {
            continue;
        }
        if (std::none_of(outputs.begin(), outputs.end(), [&](const std::string& output) { return required.contains(output); })) {
            continue;
        }
        try {
        if (op_type == "Constant") {
            const std::string tensor_name = get_string_value(get_object_value(get_object_value(node, "attributes"), "value"), "tensor");
            values[outputs[0]] = resolve_constant(root, graph, tensor_name, caches);
        } else if (op_type == "Shape") {
            values[outputs[0]] = shape_plan_tensor(values.at(inputs.at(0)));
        } else if (op_type == "Gather") {
            const int axis = get_int_value(get_object_value(node, "attributes"), "axis", 0);
            values[outputs[0]] = gather_plan_tensor(
                value_or_load_tensor(values, root, graph, inputs.at(0)), value_or_load_tensor(values, root, graph, inputs.at(1)), axis);
        } else if (op_type == "Concat") {
            const int axis = get_int_value(get_object_value(node, "attributes"), "axis", 0);
            std::vector<PlanTensor> concat_inputs;
            concat_inputs.reserve(inputs.size());
            for (const auto& input_name : inputs) {
                concat_inputs.push_back(value_or_load_tensor(values, root, graph, input_name));
            }
            values[outputs[0]] = concat_plan_tensors(concat_inputs, axis);
        } else if (op_type == "Reshape") {
            values[outputs[0]] = reshape_plan_tensor(
                value_or_load_tensor(values, root, graph, inputs.at(0)), value_or_load_tensor(values, root, graph, inputs.at(1)));
        } else if (op_type == "Transpose") {
            const auto perm = parse_int_array_or(get_object_value(node, "attributes"), "perm", {});
            values[outputs[0]] = transpose_plan_tensor(values.at(inputs.at(0)), perm);
        } else if (op_type == "Slice") {
            PlanTensor axes_value;
            PlanTensor steps_value;
            const PlanTensor* axes = nullptr;
            const PlanTensor* steps = nullptr;
            if (inputs.size() > 3 && !inputs[3].empty()) {
                axes_value = value_or_load_tensor(values, root, graph, inputs[3]);
                axes = &axes_value;
            }
            if (inputs.size() > 4 && !inputs[4].empty()) {
                steps_value = value_or_load_tensor(values, root, graph, inputs[4]);
                steps = &steps_value;
            }
            values[outputs[0]] = slice_plan_tensor(
                value_or_load_tensor(values, root, graph, inputs.at(0)), value_or_load_tensor(values, root, graph, inputs.at(1)),
                value_or_load_tensor(values, root, graph, inputs.at(2)), axes, steps);
        } else if (op_type == "Expand") {
            values[outputs[0]] = expand_plan_tensor(
                value_or_load_tensor(values, root, graph, inputs.at(0)), value_or_load_tensor(values, root, graph, inputs.at(1)));
        } else if (op_type == "Tile") {
            values[outputs[0]] = tile_plan_tensor(
                value_or_load_tensor(values, root, graph, inputs.at(0)), value_or_load_tensor(values, root, graph, inputs.at(1)));
        } else if (op_type == "Unsqueeze") {
            values[outputs[0]] = unsqueeze_plan_tensor(
                value_or_load_tensor(values, root, graph, inputs.at(0)), value_or_load_tensor(values, root, graph, inputs.at(1)));
        } else if (op_type == "Squeeze") {
            PlanTensor axes_value;
            const PlanTensor* axes = nullptr;
            if (inputs.size() > 1 && !inputs[1].empty()) {
                axes_value = value_or_load_tensor(values, root, graph, inputs[1]);
                axes = &axes_value;
            }
            values[outputs[0]] = squeeze_plan_tensor(value_or_load_tensor(values, root, graph, inputs.at(0)), axes);
        } else if (op_type == "Cast") {
            values[outputs[0]] = values.at(inputs.at(0));
        } else if (op_type == "ConstantOfShape") {
            float fill_value = 0.0F;
            const auto attributes = get_object_value(node, "attributes");
            try {
                const std::string tensor_name = get_string_value(get_object_value(attributes, "value"), "tensor");
                fill_value = load_numeric_plan_tensor(root, graph, tensor_name).values[0];
            } catch (const std::runtime_error&) {
            }
            values[outputs[0]] = constant_of_shape_plan_tensor(values.at(inputs.at(0)), fill_value);
        } else if (op_type == "Range") {
            values[outputs[0]] = range_plan_tensor(values.at(inputs.at(0)), values.at(inputs.at(1)), values.at(inputs.at(2)));
        } else if (op_type == "LayerNormalization") {
            const auto attributes = get_object_value(node, "attributes");
            const float epsilon = get_float_value(attributes, "epsilon", 1.0e-5F);
            const PlanTensor weight_tensor = resolve_constant(root, graph, inputs.at(1), caches);
            const PlanTensor bias_tensor = resolve_constant(root, graph, inputs.at(2), caches);
            values[outputs[0]] = layer_norm_plan_tensor(values.at(inputs.at(0)), weight_tensor.values, bias_tensor.values, epsilon);
        } else if (op_type == "MatMulNBits") {
            const auto& source = values.at(inputs.at(0));
            const auto source_shape = source.dims();
            if (source_shape.empty()) {
                throw std::runtime_error("MatMulNBits input must have rank >= 1");
            }
            const std::size_t k = source_shape.back();
            const std::size_t rows = source.values.size() / k;
            const Int4Linear linear = resolve_linear(root, graph, graph_label, node_name, caches);
            PlanTensor output;
            auto output_shape = source_shape;
            output_shape.back() = linear.output_size();
            output.set_shape(output_shape);
            output.values.resize(rows * linear.output_size());
            linear.run_into(source.values.data(), rows, k, output.values.data());
            values[outputs[0]] = std::move(output);
        } else if (op_type == "Sigmoid") {
            PlanTensor output = values.at(inputs.at(0));
            for (float& value : output.values) {
                value = 1.0F / (1.0F + std::exp(-value));
            }
            values[outputs[0]] = std::move(output);
        } else if (op_type == "MatMul") {
            values[outputs[0]] = matmul_plan_tensor(
                value_or_load_tensor(values, root, graph, inputs.at(0)), value_or_load_tensor(values, root, graph, inputs.at(1)));
        } else if (op_type == "Softmax") {
            values[outputs[0]] = softmax_plan_tensor(values.at(inputs.at(0)));
        } else if (op_type == "Split") {
            const int axis = get_int_value(get_object_value(node, "attributes"), "axis", 0);
            const auto split_outputs = split_plan_tensor(values.at(inputs.at(0)), outputs.size(), axis);
            for (std::size_t index = 0; index < outputs.size(); ++index) {
                values[outputs[index]] = split_outputs[index];
            }
        } else if (op_type == "Conv") {
            const auto attributes = get_object_value(node, "attributes");
            const int groups = get_int_value(attributes, "group", 1);
            const auto pads = parse_int_array_or(attributes, "pads", {});
            const auto strides = parse_int_array_or(attributes, "strides", {1});
            const auto dilations = parse_int_array_or(attributes, "dilations", {1});
            const PlanTensor weight = values.contains(inputs.at(1)) ? values.at(inputs.at(1))
                                                                    : load_numeric_plan_tensor(root, graph, inputs.at(1));
            PlanTensor bias;
            const PlanTensor* bias_ptr = nullptr;
            if (inputs.size() > 2 && !inputs[2].empty()) {
                bias = values.contains(inputs.at(2)) ? values.at(inputs.at(2)) : load_numeric_plan_tensor(root, graph, inputs.at(2));
                bias_ptr = &bias;
            }
            values[outputs[0]] = conv_plan_tensor(values.at(inputs.at(0)), weight, bias_ptr, groups, pads, strides, dilations);
        } else if (op_type == "Pad") {
            const float pad_value = inputs.size() > 2 && !inputs[2].empty()
                                        ? value_or_load_tensor(values, root, graph, inputs[2]).values[0]
                                        : 0.0F;
            values[outputs[0]] = pad_plan_tensor(
                value_or_load_tensor(values, root, graph, inputs.at(0)), value_or_load_tensor(values, root, graph, inputs.at(1)), pad_value);
        } else if (op_type == "Neg" || op_type == "Relu" || op_type == "Not") {
            values[outputs[0]] = unary_plan_tensor(values.at(inputs.at(0)), op_type);
        } else if (op_type == "Clip") {
            const PlanTensor* min_value = inputs.size() > 1 && !inputs[1].empty() ? &values.at(inputs[1]) : nullptr;
            const PlanTensor* max_value = inputs.size() > 2 && !inputs[2].empty() ? &values.at(inputs[2]) : nullptr;
            values[outputs[0]] = clip_plan_tensor(values.at(inputs.at(0)), min_value, max_value);
        } else if (op_type == "Where") {
            values[outputs[0]] = where_plan_tensor(
                value_or_load_tensor(values, root, graph, inputs.at(0)), value_or_load_tensor(values, root, graph, inputs.at(1)),
                value_or_load_tensor(values, root, graph, inputs.at(2)));
        } else if (op_type == "Add" || op_type == "Mul" || op_type == "Sub" || op_type == "Div" ||
                   op_type == "Equal" || op_type == "Less" || op_type == "LessOrEqual" ||
                   op_type == "GreaterOrEqual" || op_type == "And") {
            values[outputs[0]] = binary_plan_tensor(
                value_or_load_tensor(values, root, graph, inputs.at(0)), value_or_load_tensor(values, root, graph, inputs.at(1)), op_type);
        } else {
            throw std::runtime_error("unsupported op in plan subset executor: " + op_type);
        }
        } catch (const std::exception& e) {
            throw std::runtime_error(std::string("node ") + std::to_string(visited_nodes) + " [" + op_type + "] " + node_name + ": " + e.what());
        }
    }
    return values;
}

py::array_t<float> plan_tensor_to_array(const PlanTensor& output) {
    const std::vector<std::size_t> shape = output.dims().empty() ? std::vector<std::size_t>{output.rows, output.cols} : output.dims();
    std::vector<py::ssize_t> py_shape;
    py_shape.reserve(shape.size());
    for (const auto dim : shape) {
        py_shape.push_back(static_cast<py::ssize_t>(dim));
    }
    auto result = py::array_t<float>(py_shape);
    const auto result_info = result.request();
    std::copy(output.values.begin(), output.values.end(), static_cast<float*>(result_info.ptr));
    return result;
}

py::array_t<float> execute_plan_subset(
    const std::string& artifact_dir,
    const std::string& graph_label,
    py::array_t<float, py::array::c_style | py::array::forcecast> input) {
    const fs::path root(artifact_dir);
    const std::string manifest = read_text_file(root / "manifest.json");
    const auto graph = find_graph_object(manifest, graph_label);
    std::unordered_map<std::string, PlanTensor> values;
    values["input"] = make_plan_tensor_from_buffer(input.request());
    const auto output_names = parse_string_array(graph, "output_names");
    const std::vector<std::string> requested_outputs{output_names.empty() ? std::string("output") : output_names[0]};
    values = execute_plan_values(root, graph, graph_label, std::move(values), requested_outputs, -1, nullptr);
    return plan_tensor_to_array(values.at(requested_outputs[0]));
}

py::dict execute_plan_subset_named(
    const std::string& artifact_dir,
    const std::string& graph_label,
    py::dict inputs,
    py::object output_names,
    int max_nodes) {
    const fs::path root(artifact_dir);
    const std::string manifest = read_text_file(root / "manifest.json");
    const auto graph = find_graph_object(manifest, graph_label);
    std::unordered_map<std::string, PlanTensor> values;
    for (const auto item : inputs) {
        const std::string name = py::cast<std::string>(item.first);
        auto array = py::cast<py::array_t<float, py::array::c_style | py::array::forcecast>>(item.second);
        values[name] = make_plan_tensor_from_buffer(array.request());
    }
    std::vector<std::string> requested_outputs;
    if (output_names.is_none()) {
        requested_outputs = parse_string_array(graph, "output_names");
    } else {
        requested_outputs = py::cast<std::vector<std::string>>(output_names);
    }
    values = execute_plan_values(root, graph, graph_label, std::move(values), requested_outputs, max_nodes, nullptr);
    py::dict result;
    for (const auto& name : requested_outputs) {
        result[py::str(name)] = plan_tensor_to_array(values.at(name));
    }
    return result;
}

py::dict graph_plan_info(const std::string& artifact_dir, const std::string& graph_label) {
    const std::string manifest = read_text_file(fs::path(artifact_dir) / "manifest.json");
    const auto graph = find_graph_object(manifest, graph_label);
    const auto nodes = split_top_level_objects(get_array_value(graph, "nodes"));
    const auto tensors = split_top_level_objects(get_array_value(graph, "tensors"));
    py::dict op_counts;
    for (const auto node : nodes) {
        const std::string op_type = get_string_value(node, "op_type");
        const py::str key(op_type);
        op_counts[key] = op_counts.contains(key) ? op_counts[key].cast<int>() + 1 : 1;
    }
    py::dict role_counts;
    for (const auto tensor : tensors) {
        const std::string role = get_string_value(tensor, "role");
        const py::str key(role);
        role_counts[key] = role_counts.contains(key) ? role_counts[key].cast<int>() + 1 : 1;
    }
    py::dict result;
    result["graph_label"] = graph_label;
    result["execution_plan_version"] = get_int_value(graph, "execution_plan_version");
    result["declared_node_count"] = get_int_value(graph, "node_count");
    result["node_count"] = nodes.size();
    result["tensor_count"] = tensors.size();
    try {
        result["value_count"] = split_top_level_objects(get_array_value(graph, "values")).size();
    } catch (const std::runtime_error&) {
        result["value_count"] = 0;
    }
    result["matmul_nbits_count"] = get_int_value(graph, "matmul_nbits_count");
    result["op_counts"] = op_counts;
    result["tensor_role_counts"] = role_counts;
    return result;
}

py::dict graph_plan_constant_info(const std::string& artifact_dir, const std::string& graph_label) {
    const fs::path root(artifact_dir);
    const std::string manifest = read_text_file(root / "manifest.json");
    const auto graph = find_graph_object(manifest, graph_label);
    const auto nodes = split_top_level_objects(get_array_value(graph, "nodes"));
    py::list constants;
    std::size_t materialized_bytes = 0;
    std::size_t constant_node_count = 0;
    for (const auto node : nodes) {
        if (get_string_value(node, "op_type") != "Constant") {
            continue;
        }
        ++constant_node_count;
        const auto attributes = get_object_value(node, "attributes");
        std::string tensor_name;
        try {
            tensor_name = get_string_value(get_object_value(attributes, "value"), "tensor");
        } catch (const std::runtime_error&) {
            continue;
        }
        const TensorMeta tensor = find_tensor(graph, tensor_name);
        const auto payload = read_binary_file(root / tensor.file);
        materialized_bytes += payload.size();
        py::dict item;
        item["node_name"] = get_string_value(node, "name");
        item["tensor"] = tensor_name;
        item["file"] = tensor.file;
        item["numpy_dtype"] = tensor.numpy_dtype;
        item["shape"] = tensor.shape;
        item["byte_size"] = payload.size();
        constants.append(item);
    }
    py::dict result;
    result["graph_label"] = graph_label;
    result["constant_node_count"] = constant_node_count;
    result["materialized_count"] = constants.size();
    result["materialized_bytes"] = materialized_bytes;
    result["constants"] = constants;
    return result;
}

bool is_plan_subset_supported_op(const std::string& op_type) {
    return op_type == "Constant" || op_type == "Shape" || op_type == "Gather" || op_type == "Unsqueeze" ||
           op_type == "Concat" || op_type == "Reshape" || op_type == "Transpose" || op_type == "Squeeze" ||
           op_type == "Slice" || op_type == "Expand" || op_type == "Tile" || op_type == "Pad" ||
           op_type == "Cast" || op_type == "ConstantOfShape" || op_type == "Range" ||
           op_type == "LayerNormalization" || op_type == "MatMulNBits" || op_type == "Conv" || op_type == "Sigmoid" ||
           op_type == "Mul" || op_type == "Add" || op_type == "Sub" || op_type == "Div" ||
           op_type == "MatMul" || op_type == "Softmax" || op_type == "Split" ||
           op_type == "Neg" || op_type == "Relu" || op_type == "Clip" || op_type == "Equal" ||
           op_type == "Less" || op_type == "LessOrEqual" || op_type == "GreaterOrEqual" ||
           op_type == "And" || op_type == "Not" || op_type == "Where";
}

py::array_t<float> conv1d_reference(
    py::array_t<float, py::array::c_style | py::array::forcecast> input,
    py::array_t<float, py::array::c_style | py::array::forcecast> weight,
    py::object bias,
    int groups,
    int pad_left,
    int pad_right,
    int stride,
    int dilation) {
    const py::buffer_info input_info = input.request();
    const py::buffer_info weight_info = weight.request();
    if (input_info.ndim != 2 || weight_info.ndim != 3) {
        throw std::runtime_error("conv1d_reference expects input [C,T] and weight [O,C_per_group,K]");
    }
    if (groups <= 0 || stride <= 0 || dilation <= 0) {
        throw std::runtime_error("conv1d_reference groups/stride/dilation must be positive");
    }
    const auto channels = static_cast<std::size_t>(input_info.shape[0]);
    const auto input_time = static_cast<std::size_t>(input_info.shape[1]);
    const auto output_channels = static_cast<std::size_t>(weight_info.shape[0]);
    const auto channels_per_group = static_cast<std::size_t>(weight_info.shape[1]);
    const auto kernel = static_cast<std::size_t>(weight_info.shape[2]);
    const auto group_count = static_cast<std::size_t>(groups);
    if (channels != channels_per_group * group_count || output_channels % group_count != 0) {
        throw std::runtime_error("conv1d_reference group/channel mismatch");
    }
    const auto padded_time = input_time + static_cast<std::size_t>(pad_left + pad_right);
    const auto effective_kernel = static_cast<std::size_t>(dilation) * (kernel - 1) + 1;
    if (padded_time < effective_kernel) {
        throw std::runtime_error("conv1d_reference effective kernel exceeds padded input");
    }
    const auto output_time = (padded_time - effective_kernel) / static_cast<std::size_t>(stride) + 1;
    auto output = py::array_t<float>({output_channels, output_time});
    const auto output_info = output.request();
    const auto* x = static_cast<const float*>(input_info.ptr);
    const auto* w = static_cast<const float*>(weight_info.ptr);
    auto* y = static_cast<float*>(output_info.ptr);
    std::vector<float> bias_values(output_channels, 0.0F);
    if (!bias.is_none()) {
        auto bias_array = py::cast<py::array_t<float, py::array::c_style | py::array::forcecast>>(bias);
        const py::buffer_info bias_info = bias_array.request();
        if (bias_info.ndim != 1 || static_cast<std::size_t>(bias_info.shape[0]) != output_channels) {
            throw std::runtime_error("conv1d_reference bias must be [O]");
        }
        const auto* b = static_cast<const float*>(bias_info.ptr);
        std::copy(b, b + output_channels, bias_values.begin());
    }
    const std::size_t outputs_per_group = output_channels / group_count;
    for (std::size_t oc = 0; oc < output_channels; ++oc) {
        const std::size_t group = oc / outputs_per_group;
        for (std::size_t ot = 0; ot < output_time; ++ot) {
            float acc = bias_values[oc];
            for (std::size_t icg = 0; icg < channels_per_group; ++icg) {
                const std::size_t ic = group * channels_per_group + icg;
                for (std::size_t k = 0; k < kernel; ++k) {
                    const auto padded_index = static_cast<long>(ot * static_cast<std::size_t>(stride) + k * static_cast<std::size_t>(dilation));
                    const long input_index = padded_index - pad_left;
                    if (input_index < 0 || input_index >= static_cast<long>(input_time)) {
                        continue;
                    }
                    acc += x[ic * input_time + static_cast<std::size_t>(input_index)] *
                           w[(oc * channels_per_group + icg) * kernel + k];
                }
            }
            y[oc * output_time + ot] = acc;
        }
    }
    return output;
}

py::array_t<float> conv2d_reference(
    py::array_t<float, py::array::c_style | py::array::forcecast> input,
    py::array_t<float, py::array::c_style | py::array::forcecast> weight,
    py::object bias,
    int groups,
    std::array<int, 4> pads,
    std::array<int, 2> strides,
    std::array<int, 2> dilations) {
    const py::buffer_info input_info = input.request();
    const py::buffer_info weight_info = weight.request();
    if (input_info.ndim != 3 || weight_info.ndim != 4) {
        throw std::runtime_error("conv2d_reference expects input [C,H,W] and weight [O,C_per_group,KH,KW]");
    }
    if (groups <= 0 || strides[0] <= 0 || strides[1] <= 0 || dilations[0] <= 0 || dilations[1] <= 0) {
        throw std::runtime_error("conv2d_reference groups/strides/dilations must be positive");
    }
    const auto channels = static_cast<std::size_t>(input_info.shape[0]);
    const auto input_h = static_cast<std::size_t>(input_info.shape[1]);
    const auto input_w = static_cast<std::size_t>(input_info.shape[2]);
    const auto output_channels = static_cast<std::size_t>(weight_info.shape[0]);
    const auto channels_per_group = static_cast<std::size_t>(weight_info.shape[1]);
    const auto kernel_h = static_cast<std::size_t>(weight_info.shape[2]);
    const auto kernel_w = static_cast<std::size_t>(weight_info.shape[3]);
    const auto group_count = static_cast<std::size_t>(groups);
    if (channels != channels_per_group * group_count || output_channels % group_count != 0) {
        throw std::runtime_error("conv2d_reference group/channel mismatch");
    }
    const auto padded_h = input_h + static_cast<std::size_t>(pads[0] + pads[2]);
    const auto padded_w = input_w + static_cast<std::size_t>(pads[1] + pads[3]);
    const auto effective_h = static_cast<std::size_t>(dilations[0]) * (kernel_h - 1) + 1;
    const auto effective_w = static_cast<std::size_t>(dilations[1]) * (kernel_w - 1) + 1;
    if (padded_h < effective_h || padded_w < effective_w) {
        throw std::runtime_error("conv2d_reference effective kernel exceeds padded input");
    }
    const auto output_h = (padded_h - effective_h) / static_cast<std::size_t>(strides[0]) + 1;
    const auto output_w = (padded_w - effective_w) / static_cast<std::size_t>(strides[1]) + 1;
    auto output = py::array_t<float>({output_channels, output_h, output_w});
    const auto output_info = output.request();
    const auto* x = static_cast<const float*>(input_info.ptr);
    const auto* w = static_cast<const float*>(weight_info.ptr);
    auto* y = static_cast<float*>(output_info.ptr);
    std::vector<float> bias_values(output_channels, 0.0F);
    if (!bias.is_none()) {
        auto bias_array = py::cast<py::array_t<float, py::array::c_style | py::array::forcecast>>(bias);
        const py::buffer_info bias_info = bias_array.request();
        if (bias_info.ndim != 1 || static_cast<std::size_t>(bias_info.shape[0]) != output_channels) {
            throw std::runtime_error("conv2d_reference bias must be [O]");
        }
        const auto* b = static_cast<const float*>(bias_info.ptr);
        std::copy(b, b + output_channels, bias_values.begin());
    }
    const std::size_t outputs_per_group = output_channels / group_count;
    for (std::size_t oc = 0; oc < output_channels; ++oc) {
        const std::size_t group = oc / outputs_per_group;
        for (std::size_t oh = 0; oh < output_h; ++oh) {
            for (std::size_t ow = 0; ow < output_w; ++ow) {
                float acc = bias_values[oc];
                for (std::size_t icg = 0; icg < channels_per_group; ++icg) {
                    const std::size_t ic = group * channels_per_group + icg;
                    for (std::size_t kh = 0; kh < kernel_h; ++kh) {
                        const long ih = static_cast<long>(oh * static_cast<std::size_t>(strides[0]) +
                                                           kh * static_cast<std::size_t>(dilations[0])) -
                                        pads[0];
                        if (ih < 0 || ih >= static_cast<long>(input_h)) {
                            continue;
                        }
                        for (std::size_t kw = 0; kw < kernel_w; ++kw) {
                            const long iw = static_cast<long>(ow * static_cast<std::size_t>(strides[1]) +
                                                               kw * static_cast<std::size_t>(dilations[1])) -
                                            pads[1];
                            if (iw < 0 || iw >= static_cast<long>(input_w)) {
                                continue;
                            }
                            acc += x[(ic * input_h + static_cast<std::size_t>(ih)) * input_w +
                                     static_cast<std::size_t>(iw)] *
                                   w[((oc * channels_per_group + icg) * kernel_h + kh) * kernel_w + kw];
                        }
                    }
                }
                y[(oc * output_h + oh) * output_w + ow] = acc;
            }
        }
    }
    return output;
}

py::dict graph_plan_dependency_info(
    const std::string& artifact_dir,
    const std::string& graph_label,
    std::vector<std::string> output_names,
    int max_nodes) {
    const std::string manifest = read_text_file(fs::path(artifact_dir) / "manifest.json");
    const auto graph = find_graph_object(manifest, graph_label);
    const auto nodes = split_top_level_objects(get_array_value(graph, "nodes"));
    if (output_names.empty()) {
        output_names = parse_string_array(graph, "output_names");
    }
    const auto required = required_values_for_outputs(nodes, output_names, max_nodes);
    const std::size_t limit = max_nodes < 0 ? nodes.size() : std::min(nodes.size(), static_cast<std::size_t>(max_nodes));
    py::dict required_ops;
    std::size_t required_nodes = 0;
    for (std::size_t index = 0; index < limit; ++index) {
        const auto node = nodes[index];
        const auto outputs = parse_string_array(node, "outputs");
        const bool needed = std::any_of(outputs.begin(), outputs.end(), [&](const std::string& output) {
            return required.contains(output);
        });
        if (!needed) {
            continue;
        }
        ++required_nodes;
        const std::string op_type = get_string_value(node, "op_type");
        const py::str key(op_type);
        required_ops[key] = required_ops.contains(key) ? required_ops[key].cast<int>() + 1 : 1;
    }
    py::dict result;
    result["graph_label"] = graph_label;
    result["max_nodes"] = max_nodes;
    result["prefix_node_count"] = limit;
    result["required_node_count"] = required_nodes;
    result["skipped_node_count"] = limit - required_nodes;
    result["required_value_count"] = required.size();
    result["required_ops"] = required_ops;
    return result;
}

py::dict graph_plan_coverage_info(const std::string& artifact_dir, const std::string& graph_label) {
    const std::string manifest = read_text_file(fs::path(artifact_dir) / "manifest.json");
    const auto graph = find_graph_object(manifest, graph_label);
    const auto nodes = split_top_level_objects(get_array_value(graph, "nodes"));
    py::dict supported_ops;
    py::dict unsupported_ops;
    std::size_t supported_nodes = 0;
    for (const auto node : nodes) {
        const std::string op_type = get_string_value(node, "op_type");
        const py::str key(op_type);
        if (is_plan_subset_supported_op(op_type)) {
            ++supported_nodes;
            supported_ops[key] = supported_ops.contains(key) ? supported_ops[key].cast<int>() + 1 : 1;
        } else {
            unsupported_ops[key] = unsupported_ops.contains(key) ? unsupported_ops[key].cast<int>() + 1 : 1;
        }
    }
    py::dict result;
    result["graph_label"] = graph_label;
    result["node_count"] = nodes.size();
    result["supported_node_count"] = supported_nodes;
    result["unsupported_node_count"] = nodes.size() - supported_nodes;
    result["supported_fraction"] = nodes.empty() ? 1.0 : static_cast<double>(supported_nodes) / nodes.size();
    result["supported_ops"] = supported_ops;
    result["unsupported_ops"] = unsupported_ops;
    result["op_coverage_ready"] = (supported_nodes == nodes.size());
    // Full encode_chunk readiness additionally requires the public chunk API, cache I/O,
    // output routing, and metric gates. Keep this false until those are implemented.
    result["encode_chunk_ready"] = false;
    return result;
}

std::uint16_t float_to_f16_bits(float value) {
    return static_cast<std::uint16_t>(_cvtss_sh(value, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
}

float f16_bits_to_float(std::uint16_t value) {
    return _cvtsh_ss(value);
}

std::vector<std::uint16_t> floats_to_f16_bits(const std::vector<float>& values) {
    std::vector<std::uint16_t> out;
    out.reserve(values.size());
    for (const float value : values) {
        out.push_back(float_to_f16_bits(value));
    }
    return out;
}

void release_float_vector(std::vector<float>& values) {
    values.clear();
    values.shrink_to_fit();
}

void apply_layer_norm_raw(
    const float* input,
    std::size_t rows,
    std::size_t cols,
    const std::vector<float>& weight,
    const std::vector<float>& bias,
    float epsilon,
    float* output) {
    if (weight.size() != cols || bias.size() != cols) {
        throw std::runtime_error("direct layer LayerNorm weight/bias size mismatch");
    }
    for (std::size_t row = 0; row < rows; ++row) {
        const float* row_input = input + row * cols;
        float mean = 0.0F;
        for (std::size_t col = 0; col < cols; ++col) {
            mean += row_input[col];
        }
        mean /= static_cast<float>(cols);
        float variance = 0.0F;
        for (std::size_t col = 0; col < cols; ++col) {
            const float diff = row_input[col] - mean;
            variance += diff * diff;
        }
        variance /= static_cast<float>(cols);
        const float inv_std = 1.0F / std::sqrt(variance + epsilon);
        for (std::size_t col = 0; col < cols; ++col) {
            output[row * cols + col] = (row_input[col] - mean) * inv_std * weight[col] + bias[col];
        }
    }
}

class DirectDecoderJointStep {
  public:
    explicit DirectDecoderJointStep(std::string artifact_dir)
        : artifact_dir_(std::move(artifact_dir)), manifest_(read_text_file(fs::path(artifact_dir_) / "manifest.json")) {
        hidden_size_ = static_cast<std::size_t>(get_int_value(manifest_, "hidden_size", 640));
        encoder_dim_ = static_cast<std::size_t>(get_int_value(manifest_, "encoder_dim", 1024));
        vocab_size_ = static_cast<std::size_t>(get_int_value(manifest_, "vocab_size", 13088));
        load_weights();
    }

    py::dict info() const {
        py::dict result;
        result["artifact_dir"] = artifact_dir_;
        result["hidden_size"] = hidden_size_;
        result["encoder_dim"] = encoder_dim_;
        result["vocab_size"] = vocab_size_;
        result["tensor_count"] = 13;
        result["weight_bytes"] = storage_bytes();
        result["decoder_joint_included"] = true;
        result["onnxruntime_dependency"] = false;
        return result;
    }

    void clear_enc_proj_cache() { enc_proj_cache_ptr_ = 0; }

    std::size_t storage_bytes() const {
        return bytes(embed_) + bytes(lstm1_wr_) + bytes(lstm1_bsum_) + bytes(lstm2_wr_) + bytes(lstm2_bsum_)
            + bytes(enc_proj_w_) + bytes(enc_proj_b_) + bytes(pred_proj_w_) + bytes(pred_proj_b_)
            + bytes(joint_w_) + bytes(joint_b_);
    }

    py::dict run(
        py::array_t<float, py::array::c_style | py::array::forcecast> encoder_outputs,
        py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> targets,
        py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> target_length,
        py::array_t<float, py::array::c_style | py::array::forcecast> input_states_1,
        py::array_t<float, py::array::c_style | py::array::forcecast> input_states_2) const {
        const InputBuffers buffers = validate_and_extract_inputs(
            encoder_outputs,
            targets,
            target_length,
            input_states_1,
            input_states_2);

        run_raw(buffers.encoder_outputs, buffers.targets, buffers.target_length, buffers.input_states_1, buffers.input_states_2);

        py::dict result;
        result["outputs"] = vector_to_array(outputs_, {1, 1, 1, vocab_size_});
        result["prednet_lengths"] = vector_to_array_i32(prednet_lengths_, {1});
        result["output_states_1"] = vector_to_array(output_states_1_, {2, 1, hidden_size_});
        result["output_states_2"] = vector_to_array(output_states_2_, {2, 1, hidden_size_});
        return result;
    }

    py::dict run_argmax(
        py::array_t<float, py::array::c_style | py::array::forcecast> encoder_outputs,
        py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> targets,
        py::array_t<std::int32_t, py::array::c_style | py::array::forcecast> target_length,
        py::array_t<float, py::array::c_style | py::array::forcecast> input_states_1,
        py::array_t<float, py::array::c_style | py::array::forcecast> input_states_2) const {
        const InputBuffers buffers = validate_and_extract_inputs(
            encoder_outputs,
            targets,
            target_length,
            input_states_1,
            input_states_2);

        run_raw(buffers.encoder_outputs, buffers.targets, buffers.target_length, buffers.input_states_1, buffers.input_states_2);
        const auto [argmax, top_logit] = argmax_output();

        py::dict result;
        result["argmax"] = argmax;
        result["top_logit"] = top_logit;
        result["prednet_lengths"] = vector_to_array_i32(prednet_lengths_, {1});
        result["output_states_1"] = vector_to_array(output_states_1_, {2, 1, hidden_size_});
        result["output_states_2"] = vector_to_array(output_states_2_, {2, 1, hidden_size_});
        return result;
    }

  private:
    struct InputBuffers {
        const float* encoder_outputs;
        const std::int32_t* targets;
        const std::int32_t* target_length;
        const float* input_states_1;
        const float* input_states_2;
    };

    InputBuffers validate_and_extract_inputs(
        const py::array_t<float, py::array::c_style | py::array::forcecast>& encoder_outputs,
        const py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>& targets,
        const py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>& target_length,
        const py::array_t<float, py::array::c_style | py::array::forcecast>& input_states_1,
        const py::array_t<float, py::array::c_style | py::array::forcecast>& input_states_2) const {
        const auto enc = encoder_outputs.request();
        const auto tgt = targets.request();
        const auto tgt_len = target_length.request();
        const auto s1 = input_states_1.request();
        const auto s2 = input_states_2.request();
        if (enc.ndim != 3 || static_cast<std::size_t>(enc.shape[0]) != 1 || static_cast<std::size_t>(enc.shape[1]) != encoder_dim_
            || static_cast<std::size_t>(enc.shape[2]) != 1) {
            throw std::runtime_error("encoder_outputs must be shaped [1, encoder_dim, 1]");
        }
        if (tgt.ndim != 2 || static_cast<std::size_t>(tgt.shape[0]) != 1 || static_cast<std::size_t>(tgt.shape[1]) != 1) {
            throw std::runtime_error("targets must be shaped [1, 1]");
        }
        if (tgt_len.ndim != 1 || static_cast<std::size_t>(tgt_len.shape[0]) != 1) {
            throw std::runtime_error("target_length must be shaped [1]");
        }
        if (s1.ndim != 3 || s2.ndim != 3 || static_cast<std::size_t>(s1.shape[0]) != 2
            || static_cast<std::size_t>(s2.shape[0]) != 2 || static_cast<std::size_t>(s1.shape[1]) != 1
            || static_cast<std::size_t>(s2.shape[1]) != 1 || static_cast<std::size_t>(s1.shape[2]) != hidden_size_
            || static_cast<std::size_t>(s2.shape[2]) != hidden_size_) {
            throw std::runtime_error("input_states_1 and input_states_2 must be shaped [2, 1, hidden_size]");
        }
        return InputBuffers{
            .encoder_outputs = static_cast<const float*>(enc.ptr),
            .targets = static_cast<const std::int32_t*>(tgt.ptr),
            .target_length = static_cast<const std::int32_t*>(tgt_len.ptr),
            .input_states_1 = static_cast<const float*>(s1.ptr),
            .input_states_2 = static_cast<const float*>(s2.ptr),
        };
    }

    std::pair<std::int32_t, float> argmax_output() const {
        if (outputs_.empty()) {
            throw std::runtime_error("decoder/joint outputs are empty");
        }
        std::size_t best = 0;
        float best_value = outputs_[0];
        for (std::size_t i = 1; i < outputs_.size(); ++i) {
            if (outputs_[i] > best_value) {
                best = i;
                best_value = outputs_[i];
            }
        }
        return {static_cast<std::int32_t>(best), best_value};
    }

    void load_weights() {
        embed_ = read_float_tensor_by_name(artifact_dir_, manifest_, "decoder.prediction.embed.weight");
        lstm1_w_ = read_float_tensor_by_name(artifact_dir_, manifest_, "onnx::LSTM_205");
        lstm1_r_ = read_float_tensor_by_name(artifact_dir_, manifest_, "onnx::LSTM_206");
        lstm1_b_ = read_float_tensor_by_name(artifact_dir_, manifest_, "onnx::LSTM_207");
        lstm2_w_ = read_float_tensor_by_name(artifact_dir_, manifest_, "onnx::LSTM_225");
        lstm2_r_ = read_float_tensor_by_name(artifact_dir_, manifest_, "onnx::LSTM_226");
        lstm2_b_ = read_float_tensor_by_name(artifact_dir_, manifest_, "onnx::LSTM_227");
        enc_proj_w_ = read_float_tensor_by_name(artifact_dir_, manifest_, "onnx::MatMul_228");
        enc_proj_b_ = read_float_tensor_by_name(artifact_dir_, manifest_, "joint.enc.bias");
        pred_proj_w_ = read_float_tensor_by_name(artifact_dir_, manifest_, "onnx::MatMul_229");
        pred_proj_b_ = read_float_tensor_by_name(artifact_dir_, manifest_, "joint.pred.bias");
        joint_w_ = read_float_tensor_by_name(artifact_dir_, manifest_, "onnx::MatMul_230");
        joint_b_ = read_float_tensor_by_name(artifact_dir_, manifest_, "joint.joint_net.2.bias");
        if (embed_.size() != vocab_size_ * hidden_size_ || enc_proj_w_.size() != encoder_dim_ * hidden_size_
            || enc_proj_b_.size() != hidden_size_ || pred_proj_w_.size() != hidden_size_ * hidden_size_
            || pred_proj_b_.size() != hidden_size_ || joint_w_.size() != hidden_size_ * vocab_size_
            || joint_b_.size() != vocab_size_) {
            throw std::runtime_error("decoder/joint dense weight size mismatch");
        }
        // Fuse each LSTM layer's W and R into a single stacked weight
        // [4*hidden, 2*hidden] (row-major): row g = [W row g (hidden), R row g (hidden)].
        // ONNX LSTM W/R are [1, 4*hidden, hidden] flattened to 4*hidden*hidden floats
        // (gate-major i/o/f/c order), which the activation block below consumes
        // unchanged. Also pre-sum Wb+Rb once.
        build_fused_lstm(lstm1_w_, lstm1_r_, lstm1_b_, hidden_size_, lstm1_wr_, lstm1_bsum_);
        build_fused_lstm(lstm2_w_, lstm2_r_, lstm2_b_, hidden_size_, lstm2_wr_, lstm2_bsum_);
        // Release the now-redundant unfused LSTM weights to reclaim RSS.
        std::vector<float>().swap(lstm1_w_);
        std::vector<float>().swap(lstm1_r_);
        std::vector<float>().swap(lstm1_b_);
        std::vector<float>().swap(lstm2_w_);
        std::vector<float>().swap(lstm2_r_);
        std::vector<float>().swap(lstm2_b_);
        prepare_work_buffers();
    }

    void prepare_work_buffers() {
        embed_vec_.resize(hidden_size_);
        h1_.resize(hidden_size_);
        c1_.resize(hidden_size_);
        h2_.resize(hidden_size_);
        c2_.resize(hidden_size_);
        enc_proj_.resize(hidden_size_);
        pred_proj_.resize(hidden_size_);
        joint_act_.resize(hidden_size_);
        outputs_.resize(vocab_size_);
        lstm_concat_.resize(2 * hidden_size_);
        gates_buf_.resize(4 * hidden_size_);
        output_states_1_.resize(2 * hidden_size_);
        output_states_2_.resize(2 * hidden_size_);
        prednet_lengths_.resize(1);
    }

    static void build_fused_lstm(
        const std::vector<float>& w,
        const std::vector<float>& r,
        const std::vector<float>& b,
        std::size_t hidden,
        std::vector<float>& wr,
        std::vector<float>& bsum) {
        if (w.size() != 4 * hidden * hidden || r.size() != 4 * hidden * hidden || b.size() != 8 * hidden) {
            throw std::runtime_error("decoder/joint LSTM weight size mismatch during fusion");
        }
        wr.resize(4 * hidden * 2 * hidden);
        for (std::size_t g = 0; g < 4 * hidden; ++g) {
            std::copy(w.data() + g * hidden, w.data() + (g + 1) * hidden, wr.data() + g * 2 * hidden);
            std::copy(r.data() + g * hidden, r.data() + (g + 1) * hidden, wr.data() + g * 2 * hidden + hidden);
        }
        bsum.resize(4 * hidden);
        for (std::size_t g = 0; g < 4 * hidden; ++g) {
            bsum[g] = b[g] + b[4 * hidden + g];
        }
    }

    void run_raw(
        const float* encoder_outputs,
        const std::int32_t* targets,
        const std::int32_t* target_length,
        const float* input_states_1,
        const float* input_states_2) const {
        prednet_lengths_[0] = target_length[0];

        const std::int32_t token = targets[0];
        if (token < 0 || static_cast<std::size_t>(token) >= vocab_size_) {
            throw std::runtime_error("target token is out of decoder vocabulary range");
        }
        std::copy(
            embed_.data() + static_cast<std::size_t>(token) * hidden_size_,
            embed_.data() + static_cast<std::size_t>(token + 1) * hidden_size_,
            embed_vec_.begin());

        lstm_step_blas(embed_vec_.data(), input_states_1 + 0 * hidden_size_, input_states_2 + 0 * hidden_size_, lstm1_wr_, lstm1_bsum_, h1_, c1_, lstm_concat_, gates_buf_);
        lstm_step_blas(h1_.data(), input_states_1 + 1 * hidden_size_, input_states_2 + 1 * hidden_size_, lstm2_wr_, lstm2_bsum_, h2_, c2_, lstm_concat_, gates_buf_);

        std::copy(h1_.begin(), h1_.end(), output_states_1_.begin());
        std::copy(h2_.begin(), h2_.end(), output_states_1_.begin() + static_cast<std::ptrdiff_t>(hidden_size_));
        std::copy(c1_.begin(), c1_.end(), output_states_2_.begin());
        std::copy(c2_.begin(), c2_.end(), output_states_2_.begin() + static_cast<std::ptrdiff_t>(hidden_size_));

        // enc_proj depends only on encoder_outputs, which is constant across the
        // inner label loop (same frame). Cache it keyed on the data pointer to
        // skip the GEMV on repeat tokens within a frame. The harness calls
        // clear_enc_proj_cache() once per frame to invalidate stale pointers.
        if (enc_proj_cache_ptr_ != reinterpret_cast<std::uintptr_t>(encoder_outputs)) {
            linear(encoder_outputs, encoder_dim_, enc_proj_w_, hidden_size_, enc_proj_b_, enc_proj_);
            enc_proj_cache_ptr_ = reinterpret_cast<std::uintptr_t>(encoder_outputs);
        }
        linear(h2_.data(), hidden_size_, pred_proj_w_, hidden_size_, pred_proj_b_, pred_proj_);
        for (std::size_t i = 0; i < hidden_size_; ++i) {
            joint_act_[i] = std::max(0.0F, enc_proj_[i] + pred_proj_[i]);
        }
        linear(joint_act_.data(), hidden_size_, joint_w_, vocab_size_, joint_b_, outputs_);
    }

    static std::size_t bytes(const std::vector<float>& values) {
        return values.size() * sizeof(float);
    }

    // Weights are stored row-major as [input_dim, output_dim] (ONNX MatMul
    // layout, row stride = output_dim). The projection y = W^T x + b is a
    // transposed GEMV: y[out] = sum_i input[i] * weight[i * output_dim + out].
    // With CblasRowMajor and CblasTrans, cblas_sgemv computes exactly that over
    // M=input_dim rows, N=output_dim cols, lda=output_dim. Bias is added after.
    static void linear(
        const float* input,
        std::size_t input_dim,
        const std::vector<float>& weight,
        std::size_t output_dim,
        const std::vector<float>& bias,
        std::vector<float>& output) {
        if (output.size() != output_dim) {
            throw std::runtime_error("decoder/joint linear output buffer not pre-sized");
        }
        cblas_sgemv(
            CblasRowMajor,
            CblasTrans,
            static_cast<int>(input_dim),
            static_cast<int>(output_dim),
            1.0F,
            weight.data(),
            static_cast<int>(output_dim),
            input,
            1,
            0.0F,
            output.data(),
            1);
        for (std::size_t out = 0; out < output_dim; ++out) {
            output[out] += bias[out];
        }
    }

    static void lstm_step_blas(
        const float* x,
        const float* h0,
        const float* c0,
        const std::vector<float>& wr,
        const std::vector<float>& bsum,
        std::vector<float>& h,
        std::vector<float>& c,
        std::vector<float>& concat,
        std::vector<float>& gates) {
        const std::size_t hidden = h.size();
        if (c.size() != hidden || concat.size() != 2 * hidden || gates.size() != 4 * hidden) {
            throw std::runtime_error("decoder/joint LSTM scratch buffers not pre-sized");
        }
        // Concatenate [x (hidden), h0 (hidden)] into one 2*hidden vector.
        std::copy(x, x + hidden, concat.data());
        std::copy(h0, h0 + hidden, concat.data() + hidden);
        // gates = wr . [x; h0] + bsum, one GEMV. wr is stored row-major as
        // [4*hidden, 2*hidden] (output x input, row stride 2*hidden), so the
        // direct matrix-vector product is CblasNoTrans over M=4*hidden rows,
        // N=2*hidden cols, lda=2*hidden: gates[g] = sum_j concat[j]*wr[g*2*hidden+j].
        cblas_sgemv(
            CblasRowMajor,
            CblasNoTrans,
            static_cast<int>(4 * hidden),
            static_cast<int>(2 * hidden),
            1.0F,
            wr.data(),
            static_cast<int>(2 * hidden),
            concat.data(),
            1,
            0.0F,
            gates.data(),
            1);
        for (std::size_t g = 0; g < 4 * hidden; ++g) {
            gates[g] += bsum[g];
        }
        for (std::size_t i = 0; i < hidden; ++i) {
            const float ingate = 1.0F / (1.0F + std::exp(-gates[i]));
            const float outgate = 1.0F / (1.0F + std::exp(-gates[hidden + i]));
            const float forgetgate = 1.0F / (1.0F + std::exp(-gates[2 * hidden + i]));
            const float cellgate = std::tanh(gates[3 * hidden + i]);
            c[i] = forgetgate * c0[i] + ingate * cellgate;
            h[i] = outgate * std::tanh(c[i]);
        }
    }

    static void lstm_step(
        const float* x,
        const float* h0,
        const float* c0,
        const std::vector<float>& w,
        const std::vector<float>& r,
        const std::vector<float>& b,
        std::vector<float>& h,
        std::vector<float>& c) {
        const std::size_t hidden = h.size();
        std::vector<float> gates(4 * hidden, 0.0F);
        for (std::size_t g = 0; g < 4 * hidden; ++g) {
            float sum = b[g] + b[4 * hidden + g];
            const float* wrow = w.data() + g * hidden;
            const float* rrow = r.data() + g * hidden;
            for (std::size_t i = 0; i < hidden; ++i) {
                sum += x[i] * wrow[i];
                sum += h0[i] * rrow[i];
            }
            gates[g] = sum;
        }
        h.resize(hidden);
        c.resize(hidden);
        for (std::size_t i = 0; i < hidden; ++i) {
            const float ingate = 1.0F / (1.0F + std::exp(-gates[i]));
            const float outgate = 1.0F / (1.0F + std::exp(-gates[hidden + i]));
            const float forgetgate = 1.0F / (1.0F + std::exp(-gates[2 * hidden + i]));
            const float cellgate = std::tanh(gates[3 * hidden + i]);
            c[i] = forgetgate * c0[i] + ingate * cellgate;
            h[i] = outgate * std::tanh(c[i]);
        }
    }

    py::array_t<float> vector_to_array(const std::vector<float>& values, const std::vector<std::size_t>& shape) const {
        std::vector<py::ssize_t> py_shape;
        py_shape.reserve(shape.size());
        for (const auto dim : shape) {
            py_shape.push_back(static_cast<py::ssize_t>(dim));
        }
        py::array_t<float> out(py_shape);
        const auto info = out.request();
        std::copy(values.begin(), values.end(), static_cast<float*>(info.ptr));
        return out;
    }

    py::array_t<std::int32_t> vector_to_array_i32(const std::vector<std::int32_t>& values, const std::vector<std::size_t>& shape) const {
        std::vector<py::ssize_t> py_shape;
        py_shape.reserve(shape.size());
        for (const auto dim : shape) {
            py_shape.push_back(static_cast<py::ssize_t>(dim));
        }
        py::array_t<std::int32_t> out(py_shape);
        const auto info = out.request();
        std::copy(values.begin(), values.end(), static_cast<std::int32_t*>(info.ptr));
        return out;
    }

    fs::path artifact_dir_;
    std::string manifest_;
    std::size_t hidden_size_ = 640;
    std::size_t encoder_dim_ = 1024;
    std::size_t vocab_size_ = 13088;
    std::vector<float> embed_, lstm1_w_, lstm1_r_, lstm1_b_, lstm2_w_, lstm2_r_, lstm2_b_;
    std::vector<float> lstm1_wr_, lstm1_bsum_, lstm2_wr_, lstm2_bsum_;
    std::vector<float> enc_proj_w_, enc_proj_b_, pred_proj_w_, pred_proj_b_, joint_w_, joint_b_;
    mutable std::vector<float> embed_vec_, h1_, c1_, h2_, c2_, enc_proj_, pred_proj_, joint_act_, outputs_;
    mutable std::vector<float> lstm_concat_, gates_buf_;
    mutable std::vector<float> output_states_1_, output_states_2_;
    mutable std::vector<std::int32_t> prednet_lengths_;
    mutable std::uintptr_t enc_proj_cache_ptr_ = 0;
};

enum class DirectWeightMode {
    AllPacked,
    AllPredequantized,
    FfnPredequantized,
    FfnQOutPredequantized,
    FfnQKvOutPredequantized,
    Ffn1S4Ffn2Fp32,
    Ffn1S4Ffn2Fp32AttnKvOutPredequantized,
    Ffn1S4Ffn2Fp32AttnQKvOutPredequantized,
    Ffn1S4Ffn2Fp32AttnQKvOutPredequantizedConvFp16Storage,
    Ffn1S4Ffn2Fp32AttnQKvOutPredequantizedConvFp16StorageKvFused,
    Ffn1S4Ffn2Q4FusedAttnQKvOutPredequantized,
    Ffn1S4Ffn2Q4FusedAttnQKvOutPredequantizedConvFp16Storage,
    Ffn1S4Ffn2Fp32AttnQKvOutQ4Fused,
};

DirectWeightMode parse_direct_weight_mode(const std::string& mode) {
    if (mode == "all_packed" || mode == "packed") {
        return DirectWeightMode::AllPacked;
    }
    if (mode == "all_predequant" || mode == "all_predequantized" || mode == "predequantized") {
        return DirectWeightMode::AllPredequantized;
    }
    if (mode == "ffn_predequant" || mode == "ffn_predequantized") {
        return DirectWeightMode::FfnPredequantized;
    }
    if (mode == "ffn_qout_predequant" || mode == "ffn_q_out_predequant" || mode == "ffn_qout_predequantized") {
        return DirectWeightMode::FfnQOutPredequantized;
    }
    if (mode == "ffn_qkvout_predequant" || mode == "ffn_qkv_out_predequant" || mode == "ffn_qkvout_predequantized") {
        return DirectWeightMode::FfnQKvOutPredequantized;
    }
    if (mode == "ffn1_s4_ffn2_fp32" || mode == "mixed_s4_ffn1_fp32_ffn2") {
        return DirectWeightMode::Ffn1S4Ffn2Fp32;
    }
    if (mode == "ffn1_s4_ffn2_fp32_attn_kvout_predequant"
        || mode == "mixed_s4_ffn1_fp32_ffn2_attn_kvout_predequant") {
        return DirectWeightMode::Ffn1S4Ffn2Fp32AttnKvOutPredequantized;
    }
    if (mode == "ffn1_s4_ffn2_fp32_attn_qkvout_predequant"
        || mode == "mixed_s4_ffn1_fp32_ffn2_attn_qkvout_predequant") {
        return DirectWeightMode::Ffn1S4Ffn2Fp32AttnQKvOutPredequantized;
    }
    if (mode == "ffn1_s4_ffn2_fp32_attn_qkvout_predequant_conv_fp16_storage"
        || mode == "mixed_s4_ffn1_fp32_ffn2_attn_qkvout_predequant_conv_fp16_storage") {
        return DirectWeightMode::Ffn1S4Ffn2Fp32AttnQKvOutPredequantizedConvFp16Storage;
    }
    if (mode == "ffn1_s4_ffn2_fp32_attn_qkvout_predequant_conv_fp16_storage_kvfused"
        || mode == "mixed_s4_ffn1_fp32_ffn2_attn_qkvout_predequant_conv_fp16_storage_kvfused") {
        return DirectWeightMode::Ffn1S4Ffn2Fp32AttnQKvOutPredequantizedConvFp16StorageKvFused;
    }
    if (mode == "ffn1_s4_ffn2_q4fused_attn_qkvout_predequant"
        || mode == "mixed_s4_ffn1_q4fused_ffn2_attn_qkvout_predequant") {
        return DirectWeightMode::Ffn1S4Ffn2Q4FusedAttnQKvOutPredequantized;
    }
    if (mode == "ffn1_s4_ffn2_q4fused_attn_qkvout_predequant_conv_fp16_storage"
        || mode == "mixed_s4_ffn1_q4fused_ffn2_attn_qkvout_predequant_conv_fp16_storage") {
        return DirectWeightMode::Ffn1S4Ffn2Q4FusedAttnQKvOutPredequantizedConvFp16Storage;
    }
    if (mode == "ffn1_s4_ffn2_fp32_attn_qkvout_q4fused"
        || mode == "mixed_s4_ffn1_fp32_ffn2_attn_qkvout_q4fused") {
        return DirectWeightMode::Ffn1S4Ffn2Fp32AttnQKvOutQ4Fused;
    }
    throw std::runtime_error(
        "unknown direct weight mode: " + mode
        + " (expected all_packed, all_predequant, ffn_predequant, ffn_qout_predequant, ffn_qkvout_predequant, "
          "ffn1_s4_ffn2_fp32, ffn1_s4_ffn2_fp32_attn_kvout_predequant, "
          "ffn1_s4_ffn2_fp32_attn_qkvout_predequant, "
          "ffn1_s4_ffn2_fp32_attn_qkvout_predequant_conv_fp16_storage, "
          "ffn1_s4_ffn2_fp32_attn_qkvout_predequant_conv_fp16_storage_kvfused, "
          "ffn1_s4_ffn2_q4fused_attn_qkvout_predequant, "
          "ffn1_s4_ffn2_q4fused_attn_qkvout_predequant_conv_fp16_storage, "
          "or ffn1_s4_ffn2_fp32_attn_qkvout_q4fused)");
}

std::string direct_weight_mode_label(DirectWeightMode mode) {
    switch (mode) {
        case DirectWeightMode::AllPacked:
            return "all_packed";
        case DirectWeightMode::AllPredequantized:
            return "all_predequant";
        case DirectWeightMode::FfnPredequantized:
            return "ffn_predequant";
        case DirectWeightMode::FfnQOutPredequantized:
            return "ffn_qout_predequant";
        case DirectWeightMode::FfnQKvOutPredequantized:
            return "ffn_qkvout_predequant";
        case DirectWeightMode::Ffn1S4Ffn2Fp32:
            return "ffn1_s4_ffn2_fp32";
        case DirectWeightMode::Ffn1S4Ffn2Fp32AttnKvOutPredequantized:
            return "ffn1_s4_ffn2_fp32_attn_kvout_predequant";
        case DirectWeightMode::Ffn1S4Ffn2Fp32AttnQKvOutPredequantized:
            return "ffn1_s4_ffn2_fp32_attn_qkvout_predequant";
        case DirectWeightMode::Ffn1S4Ffn2Fp32AttnQKvOutPredequantizedConvFp16Storage:
            return "ffn1_s4_ffn2_fp32_attn_qkvout_predequant_conv_fp16_storage";
        case DirectWeightMode::Ffn1S4Ffn2Fp32AttnQKvOutPredequantizedConvFp16StorageKvFused:
            return "ffn1_s4_ffn2_fp32_attn_qkvout_predequant_conv_fp16_storage_kvfused";
        case DirectWeightMode::Ffn1S4Ffn2Q4FusedAttnQKvOutPredequantized:
            return "ffn1_s4_ffn2_q4fused_attn_qkvout_predequant";
        case DirectWeightMode::Ffn1S4Ffn2Q4FusedAttnQKvOutPredequantizedConvFp16Storage:
            return "ffn1_s4_ffn2_q4fused_attn_qkvout_predequant_conv_fp16_storage";
        case DirectWeightMode::Ffn1S4Ffn2Fp32AttnQKvOutQ4Fused:
            return "ffn1_s4_ffn2_fp32_attn_qkvout_q4fused";
    }
    throw std::runtime_error("unhandled direct weight mode");
}


class DirectPreencoderExperiment {
  public:
    DirectPreencoderExperiment(std::string artifact_dir, std::string graph_label = "steady", bool precompute_projection = true)
        : artifact_dir_(std::move(artifact_dir)),
          graph_label_(std::move(graph_label)),
          manifest_(read_text_file(fs::path(artifact_dir_) / "manifest.json")),
          graph_(find_graph_object(manifest_, graph_label_)),
          out_linear_(artifact_dir_, graph_label_, "/pre_encode/out/MatMul_Q4") {
        load_weights();
        if (precompute_projection) {
            out_linear_.precompute_dequantized();
        }
        precompute_projection_ = precompute_projection;
    }

    py::dict info() const {
        py::dict result;
        result["graph_label"] = graph_label_;
        result["input_shape"] = std::vector<std::size_t>{1, 128, 41};
        result["output_shape"] = std::vector<std::size_t>{1, 4, 1024};
        result["fixed_schedule"] = true;
        result["uses_interpreter"] = false;
        result["precompute_projection"] = precompute_projection_;
        result["conv0_shape"] = std::vector<std::size_t>{1, 256, 21, 65};
        result["conv2_shape"] = std::vector<std::size_t>{1, 256, 11, 33};
        result["conv5_shape"] = std::vector<std::size_t>{1, 256, 6, 17};
        result["projection_shape"] = std::vector<std::size_t>{6, 4352, 1024};
        return result;
    }

    py::array_t<float> run(py::array_t<float, py::array::c_style | py::array::forcecast> audio_signal) const {
        const auto info = audio_signal.request();
        validate_audio(info);
        output_.resize(4 * d_model_);
        run_raw(static_cast<const float*>(info.ptr), output_.data());
        return vector_to_array(output_, {1, 4, d_model_});
    }

    py::dict benchmark(py::array_t<float, py::array::c_style | py::array::forcecast> audio_signal, int iterations = 20, int warmup = 3) const {
        if (iterations <= 0 || warmup < 0) {
            throw std::runtime_error("benchmark iterations must be > 0 and warmup must be >= 0");
        }
        const auto info = audio_signal.request();
        validate_audio(info);
        const auto* input = static_cast<const float*>(info.ptr);
        output_.resize(4 * d_model_);
        for (int i = 0; i < warmup; ++i) {
            run_raw(input, output_.data());
        }
        std::vector<double> samples_ms;
        samples_ms.reserve(static_cast<std::size_t>(iterations));
        double total_ms = 0.0;
        double min_ms = std::numeric_limits<double>::infinity();
        double max_ms = 0.0;
        for (int i = 0; i < iterations; ++i) {
            const auto start = std::chrono::steady_clock::now();
            run_raw(input, output_.data());
            const auto end = std::chrono::steady_clock::now();
            const double elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();
            samples_ms.push_back(elapsed_ms);
            total_ms += elapsed_ms;
            min_ms = std::min(min_ms, elapsed_ms);
            max_ms = std::max(max_ms, elapsed_ms);
        }
        py::dict result;
        result["iterations"] = iterations;
        result["warmup"] = warmup;
        result["mean_ms"] = total_ms / static_cast<double>(iterations);
        result["min_ms"] = min_ms;
        result["max_ms"] = max_ms;
        result["samples_ms"] = samples_ms;
        result["blas_backend"] = NEMOTRON_INT4_BLAS_BACKEND;
        result["precompute_projection"] = precompute_projection_;
        result["scratch_float_count"] = scratch_float_count();
        return result;
    }

    void run_raw(const float* audio_signal, float* output) const {
        run_raw_config(audio_signal, 41, 2, 4, output);
    }

    void run_raw_config(
        const float* audio_signal,
        std::size_t frames,
        std::size_t drop_start,
        std::size_t output_rows,
        float* output) const {
        if (frames != 33 && frames != 41) {
            throw std::runtime_error("direct preencoder only supports fixed frame counts 33 (step0) or 41 (steady)");
        }
        const std::size_t h0 = frames / 2 + 1;
        const std::size_t h2 = h0 / 2 + 1;
        const std::size_t h5 = h2 / 2 + 1;
        if (drop_start + output_rows > h5) {
            throw std::runtime_error("direct preencoder output slice exceeds available subsampled frames");
        }
        conv0_.assign(256 * h0 * 65, 0.0F);
        relu0_.assign(conv0_.size(), 0.0F);
        conv2_.assign(256 * h2 * 33, 0.0F);
        conv3_.assign(256 * h2 * 33, 0.0F);
        relu1_.assign(conv3_.size(), 0.0F);
        conv5_.assign(256 * h5 * 17, 0.0F);
        conv6_.assign(256 * h5 * 17, 0.0F);
        relu2_.assign(conv6_.size(), 0.0F);
        projection_input_.assign(h5 * 4352, 0.0F);
        projection_output_.assign(h5 * d_model_, 0.0F);

        conv0(audio_signal, frames, h0);
        relu_into(conv0_, relu0_);
        depthwise3x3_stride2(relu0_.data(), h0, 65, conv2_w_, conv2_b_, h2, 33, conv2_.data());
        pointwise1x1(conv2_.data(), h2 * 33, conv3_w_, conv3_b_, conv3_.data());
        relu_into(conv3_, relu1_);
        depthwise3x3_stride2(relu1_.data(), h2, 33, conv5_w_, conv5_b_, h5, 17, conv5_.data());
        pointwise1x1(conv5_.data(), h5 * 17, conv6_w_, conv6_b_, conv6_.data());
        relu_into(conv6_, relu2_);

        // ONNX Transpose [0,2,1,3] followed by Reshape to [1,H,4352].
        for (std::size_t h = 0; h < h5; ++h) {
            float* row = projection_input_.data() + h * 4352;
            for (std::size_t c = 0; c < 256; ++c) {
                for (std::size_t w = 0; w < 17; ++w) {
                    row[c * 17 + w] = relu2_[(c * h5 + h) * 17 + w];
                }
            }
        }
        out_linear_.run_into(projection_input_.data(), h5, 4352, projection_output_.data());
        for (std::size_t i = 0; i < h5; ++i) {
            for (std::size_t d = 0; d < d_model_; ++d) {
                projection_output_[i * d_model_ + d] += out_bias_[d];
            }
        }
        std::copy(
            projection_output_.data() + drop_start * d_model_,
            projection_output_.data() + (drop_start + output_rows) * d_model_,
            output);
    }

  private:
    void validate_audio(const py::buffer_info& info) const {
        if (info.ndim != 3 || static_cast<std::size_t>(info.shape[0]) != 1 || static_cast<std::size_t>(info.shape[1]) != 128
            || static_cast<std::size_t>(info.shape[2]) != 41) {
            throw std::runtime_error("audio_signal must be shaped [1, 128, 41] for the steady direct preencoder");
        }
    }

    py::array_t<float> vector_to_array(const std::vector<float>& values, const std::vector<std::size_t>& shape) const {
        std::vector<py::ssize_t> py_shape;
        py_shape.reserve(shape.size());
        for (const auto dim : shape) {
            py_shape.push_back(static_cast<py::ssize_t>(dim));
        }
        py::array_t<float> out(py_shape);
        const auto info = out.request();
        std::copy(values.begin(), values.end(), static_cast<float*>(info.ptr));
        return out;
    }

    void load_weights() {
        conv0_w_ = read_float_tensor_by_name(artifact_dir_, graph_, "pre_encode.conv.0.weight");
        conv0_b_ = read_float_tensor_by_name(artifact_dir_, graph_, "pre_encode.conv.0.bias");
        conv2_w_ = read_float_tensor_by_name(artifact_dir_, graph_, "pre_encode.conv.2.weight");
        conv2_b_ = read_float_tensor_by_name(artifact_dir_, graph_, "pre_encode.conv.2.bias");
        conv3_w_ = read_float_tensor_by_name(artifact_dir_, graph_, "pre_encode.conv.3.weight");
        conv3_b_ = read_float_tensor_by_name(artifact_dir_, graph_, "pre_encode.conv.3.bias");
        conv5_w_ = read_float_tensor_by_name(artifact_dir_, graph_, "pre_encode.conv.5.weight");
        conv5_b_ = read_float_tensor_by_name(artifact_dir_, graph_, "pre_encode.conv.5.bias");
        conv6_w_ = read_float_tensor_by_name(artifact_dir_, graph_, "pre_encode.conv.6.weight");
        conv6_b_ = read_float_tensor_by_name(artifact_dir_, graph_, "pre_encode.conv.6.bias");
        out_bias_ = read_float_tensor_by_name(artifact_dir_, graph_, "pre_encode.out.bias");
        if (conv0_w_.size() != 256 * 1 * 3 * 3 || conv0_b_.size() != 256 || conv2_w_.size() != 256 * 1 * 3 * 3
            || conv2_b_.size() != 256 || conv3_w_.size() != 256 * 256 || conv3_b_.size() != 256
            || conv5_w_.size() != 256 * 1 * 3 * 3 || conv5_b_.size() != 256 || conv6_w_.size() != 256 * 256
            || conv6_b_.size() != 256 || out_bias_.size() != d_model_) {
            throw std::runtime_error("direct preencoder weight size mismatch");
        }
    }

    void conv0(const float* audio_signal, std::size_t frames, std::size_t out_h) const {
        // Input audio_signal is [1,128,T]; ONNX transposes to [1,T,128] and unsqueezes to NCHW [1,1,T,128].
        // Exported preencoder pads stride-2 3x3 convs as top/left=2 and bottom/right=1.
        for (std::size_t oc = 0; oc < 256; ++oc) {
            for (std::size_t oh = 0; oh < out_h; ++oh) {
                for (std::size_t ow = 0; ow < 65; ++ow) {
                    float sum = conv0_b_[oc];
                    for (std::size_t kh = 0; kh < 3; ++kh) {
                        const int ih = static_cast<int>(oh * 2 + kh) - 2;
                        if (ih < 0 || ih >= static_cast<int>(frames)) continue;
                        for (std::size_t kw = 0; kw < 3; ++kw) {
                            const int iw = static_cast<int>(ow * 2 + kw) - 2;
                            if (iw < 0 || iw >= 128) continue;
                            const float x = audio_signal[static_cast<std::size_t>(iw) * frames + static_cast<std::size_t>(ih)];
                            const float w = conv0_w_[(oc * 3 + kh) * 3 + kw];
                            sum += x * w;
                        }
                    }
                    conv0_[(oc * out_h + oh) * 65 + ow] = sum;
                }
            }
        }
    }

    void depthwise3x3_stride2(
        const float* input,
        std::size_t in_h,
        std::size_t in_w,
        const std::vector<float>& weight,
        const std::vector<float>& bias,
        std::size_t out_h,
        std::size_t out_w,
        float* output) const {
        for (std::size_t c = 0; c < 256; ++c) {
            for (std::size_t oh = 0; oh < out_h; ++oh) {
                for (std::size_t ow = 0; ow < out_w; ++ow) {
                    float sum = bias[c];
                    for (std::size_t kh = 0; kh < 3; ++kh) {
                        const int ih = static_cast<int>(oh * 2 + kh) - 2;
                        if (ih < 0 || ih >= static_cast<int>(in_h)) continue;
                        for (std::size_t kw = 0; kw < 3; ++kw) {
                            const int iw = static_cast<int>(ow * 2 + kw) - 2;
                            if (iw < 0 || iw >= static_cast<int>(in_w)) continue;
                            sum += input[(c * in_h + static_cast<std::size_t>(ih)) * in_w + static_cast<std::size_t>(iw)]
                                * weight[(c * 3 + kh) * 3 + kw];
                        }
                    }
                    output[(c * out_h + oh) * out_w + ow] = sum;
                }
            }
        }
    }

    void pointwise1x1(
        const float* input,
        std::size_t spatial,
        const std::vector<float>& weight,
        const std::vector<float>& bias,
        float* output) const {
        // Convert NCHW [256, spatial] to rows [spatial, 256] for BLAS, then back.
        pointwise_input_.resize(spatial * 256);
        pointwise_output_.resize(spatial * 256);
        for (std::size_t s = 0; s < spatial; ++s) {
            for (std::size_t c = 0; c < 256; ++c) {
                pointwise_input_[s * 256 + c] = input[c * spatial + s];
            }
        }
        cblas_sgemm(
            CblasRowMajor,
            CblasNoTrans,
            CblasTrans,
            static_cast<int>(spatial), 256, 256,
            1.0F,
            pointwise_input_.data(), 256,
            weight.data(), 256,
            0.0F,
            pointwise_output_.data(), 256);
        for (std::size_t s = 0; s < spatial; ++s) {
            for (std::size_t c = 0; c < 256; ++c) {
                output[c * spatial + s] = pointwise_output_[s * 256 + c] + bias[c];
            }
        }
    }

    static void relu_into(const std::vector<float>& input, std::vector<float>& output) {
        output.resize(input.size());
        for (std::size_t i = 0; i < input.size(); ++i) {
            output[i] = std::max(0.0F, input[i]);
        }
    }

    std::size_t scratch_float_count() const {
        return conv0_.size() + relu0_.size() + conv2_.size() + conv3_.size() + relu1_.size() + conv5_.size()
            + conv6_.size() + relu2_.size() + projection_input_.size() + projection_output_.size()
            + pointwise_input_.size() + pointwise_output_.size() + output_.size();
    }

    fs::path artifact_dir_;
    std::string graph_label_;
    std::string manifest_;
    std::string_view graph_;
    Int4Linear out_linear_;
    bool precompute_projection_ = true;
    static constexpr std::size_t d_model_ = 1024;
    std::vector<float> conv0_w_, conv0_b_, conv2_w_, conv2_b_, conv3_w_, conv3_b_, conv5_w_, conv5_b_, conv6_w_, conv6_b_, out_bias_;
    mutable std::vector<float> conv0_, relu0_, conv2_, conv3_, relu1_, conv5_, conv6_, relu2_;
    mutable std::vector<float> projection_input_, projection_output_, pointwise_input_, pointwise_output_, output_;
};

class DirectLayerWeights {
  public:
    DirectLayerWeights(
        std::string artifact_dir,
        std::string graph_label,
        DirectWeightMode weight_mode,
        std::size_t layer_index)
        : artifact_dir_(std::move(artifact_dir)),
          graph_label_(std::move(graph_label)),
          manifest_(read_text_file(fs::path(artifact_dir_) / "manifest.json")),
          graph_(find_graph_object(manifest_, graph_label_)),
          layer_index_(layer_index),
          weight_mode_(weight_mode),
          ff1_linear1_(artifact_dir_, graph_label_, layer_node("/feed_forward1/linear1/MatMul_Q4")),
          ff1_linear2_(artifact_dir_, graph_label_, layer_node("/feed_forward1/linear2/MatMul_Q4")),
          pos_linear_(artifact_dir_, graph_label_, layer_node("/self_attn/linear_pos/MatMul_Q4")),
          q_linear_(artifact_dir_, graph_label_, layer_node("/self_attn/linear_q/MatMul_Q4")),
          k_linear_(artifact_dir_, graph_label_, layer_node("/self_attn/linear_k/MatMul_Q4")),
          v_linear_(artifact_dir_, graph_label_, layer_node("/self_attn/linear_v/MatMul_Q4")),
          out_linear_(artifact_dir_, graph_label_, layer_node("/self_attn/linear_out/MatMul_Q4")),
          ff2_linear1_(artifact_dir_, graph_label_, layer_node("/feed_forward2/linear1/MatMul_Q4")),
          ff2_linear2_(artifact_dir_, graph_label_, layer_node("/feed_forward2/linear2/MatMul_Q4")) {
        load_layer_tensors();
        apply_weight_mode();
        if (VulkanQ4FfnChain::enabled_by_env()) {
            enable_vulkan_ffn_chains();
        }
        precompute_linears_ = weight_mode_ != DirectWeightMode::AllPacked;
    }

    py::dict info() const {
        py::dict result;
        result["graph_label"] = graph_label_;
        result["layer"] = layer_index_;
        result["weight_mode"] = direct_weight_mode_label(weight_mode_);
        result["precompute_linears"] = precompute_linears_;
        result["precomputed_linears"] = precomputed_linears_;
        result["s4_u8_linears"] = s4_u8_linears_;
        result["vulkan_ffn_enabled"] = vulkan_ffn_enabled_;
        result["vulkan_ffn1_enabled"] = ff1_vulkan_chain_ != nullptr;
        result["vulkan_ffn2_enabled"] = ff2_vulkan_chain_ != nullptr;
        result["linears"] = 9;
        result["storage_bytes"] = storage_bytes_info();
        return result;
    }

    py::dict storage_bytes_info() const {
        const std::size_t ffn_linear1_s4_u8_bytes = optional_storage_bytes(ff1_linear1_s4_) + optional_storage_bytes(ff2_linear1_s4_);
        const std::size_t attention_q4_fused_bytes = optional_storage_bytes(q_linear_q4_fused_) + optional_storage_bytes(k_linear_q4_fused_)
            + optional_storage_bytes(v_linear_q4_fused_) + optional_storage_bytes(out_linear_q4_fused_);
        const std::size_t feed_forward_linear2_q4_fused_bytes = optional_storage_bytes(ff1_linear2_q4_fused_) + optional_storage_bytes(ff2_linear2_q4_fused_);
        const std::size_t retained_packed_q4_bytes = ff1_linear1_.packed_storage_bytes() + ff1_linear2_.packed_storage_bytes()
            + ff2_linear1_.packed_storage_bytes() + ff2_linear2_.packed_storage_bytes() + pos_linear_.packed_storage_bytes()
            + q_linear_.packed_storage_bytes() + k_linear_.packed_storage_bytes() + v_linear_.packed_storage_bytes()
            + out_linear_.packed_storage_bytes();
        const std::size_t fp32_predequant_bytes = ff1_linear1_.dequant_storage_bytes() + ff1_linear2_.dequant_storage_bytes()
            + ff2_linear1_.dequant_storage_bytes() + ff2_linear2_.dequant_storage_bytes() + pos_linear_.dequant_storage_bytes()
            + q_linear_.dequant_storage_bytes() + k_linear_.dequant_storage_bytes() + v_linear_.dequant_storage_bytes()
            + out_linear_.dequant_storage_bytes() + vector_bytes(kv_fused_dequant_);
        const std::size_t feed_forward_linear1_fp32_bytes = ff1_linear1_.dequant_storage_bytes() + ff2_linear1_.dequant_storage_bytes();
        const std::size_t feed_forward_linear2_fp32_bytes = ff1_linear2_.dequant_storage_bytes() + ff2_linear2_.dequant_storage_bytes();
        const std::size_t attention_q_fp32_bytes = q_linear_.dequant_storage_bytes();
        const std::size_t attention_kv_fused_fp32_bytes = vector_bytes(kv_fused_dequant_);
        const std::size_t attention_k_fp32_bytes = k_linear_.dequant_storage_bytes() + attention_kv_fused_fp32_bytes / 2;
        const std::size_t attention_v_fp32_bytes = v_linear_.dequant_storage_bytes() + attention_kv_fused_fp32_bytes / 2;
        const std::size_t attention_out_fp32_bytes = out_linear_.dequant_storage_bytes();
        const std::size_t attention_fp32_predequant_bytes = attention_q_fp32_bytes + attention_k_fp32_bytes
            + attention_v_fp32_bytes + attention_out_fp32_bytes;
        const std::size_t pos_fp32_predequant_bytes = pos_linear_.dequant_storage_bytes();
        const std::size_t conv_weight_fp32_bytes = vector_bytes(conv_pw1_weight_) + vector_bytes(conv_dw_weight_) + vector_bytes(conv_pw2_weight_);
        const std::size_t conv_weight_fp16_bytes = vector_bytes(conv_pw1_weight_f16_) + vector_bytes(conv_dw_weight_f16_) + vector_bytes(conv_pw2_weight_f16_);
        const std::size_t conv_weight_bytes = conv_weight_fp32_bytes + conv_weight_fp16_bytes;
        const std::size_t aux_weight_bytes = vector_bytes(norm_ff1_weight_) + vector_bytes(norm_ff1_bias_)
            + vector_bytes(norm_self_att_weight_) + vector_bytes(norm_self_att_bias_) + vector_bytes(norm_conv_weight_)
            + vector_bytes(norm_conv_bias_) + vector_bytes(conv_bn_weight_) + vector_bytes(conv_bn_bias_)
            + vector_bytes(norm_ff2_weight_) + vector_bytes(norm_ff2_bias_) + vector_bytes(norm_out_weight_)
            + vector_bytes(norm_out_bias_) + vector_bytes(pos_bias_u_) + vector_bytes(pos_bias_v_);
        py::dict result;
        result["retained_packed_q4_bytes"] = retained_packed_q4_bytes;
        result["fp32_predequant_bytes"] = fp32_predequant_bytes;
        result["feed_forward_linear1_s4_u8_bytes"] = ffn_linear1_s4_u8_bytes;
        result["feed_forward_linear1_fp32_bytes"] = feed_forward_linear1_fp32_bytes;
        result["feed_forward_linear2_fp32_bytes"] = feed_forward_linear2_fp32_bytes;
        result["feed_forward_linear2_q4_fused_bytes"] = feed_forward_linear2_q4_fused_bytes;
        result["attention_fp32_predequant_bytes"] = attention_fp32_predequant_bytes;
        result["attention_q_fp32_bytes"] = attention_q_fp32_bytes;
        result["attention_k_fp32_bytes"] = attention_k_fp32_bytes;
        result["attention_v_fp32_bytes"] = attention_v_fp32_bytes;
        result["attention_out_fp32_bytes"] = attention_out_fp32_bytes;
        result["attention_kv_fused_fp32_bytes"] = attention_kv_fused_fp32_bytes;
        result["uses_attention_kv_fused_projection"] = !kv_fused_dequant_.empty();
        result["attention_q4_fused_bytes"] = attention_q4_fused_bytes;
        result["pos_fp32_predequant_bytes"] = pos_fp32_predequant_bytes;
        result["conv_weight_fp32_bytes"] = conv_weight_fp32_bytes;
        result["conv_weight_fp16_bytes"] = conv_weight_fp16_bytes;
        result["conv_weight_bytes"] = conv_weight_bytes;
        result["aux_weight_bytes"] = aux_weight_bytes;
        result["projected_pos_cache_bytes"] = 0;
        result["uses_conv_fp16_storage"] = conv_fp16_storage_;
        result["total_weight_bytes"] = retained_packed_q4_bytes + fp32_predequant_bytes + ffn_linear1_s4_u8_bytes
            + attention_q4_fused_bytes + feed_forward_linear2_q4_fused_bytes + conv_weight_bytes + aux_weight_bytes;
        return result;
    }

    std::string layer_node(const std::string& suffix) const {
        return "/layers." + std::to_string(layer_index_) + suffix;
    }

    std::string layer_tensor(const std::string& suffix) const {
        return "layers." + std::to_string(layer_index_) + suffix;
    }

    void load_layer_tensors() {
        norm_ff1_weight_ = read_float_tensor_by_name(artifact_dir_, graph_, layer_tensor(".norm_feed_forward1.weight"));
        norm_ff1_bias_ = read_float_tensor_by_name(artifact_dir_, graph_, layer_tensor(".norm_feed_forward1.bias"));
        norm_self_att_weight_ = read_float_tensor_by_name(artifact_dir_, graph_, layer_tensor(".norm_self_att.weight"));
        norm_self_att_bias_ = read_float_tensor_by_name(artifact_dir_, graph_, layer_tensor(".norm_self_att.bias"));
        norm_conv_weight_ = read_float_tensor_by_name(artifact_dir_, graph_, layer_tensor(".norm_conv.weight"));
        norm_conv_bias_ = read_float_tensor_by_name(artifact_dir_, graph_, layer_tensor(".norm_conv.bias"));
        conv_bn_weight_ = read_float_tensor_by_name(artifact_dir_, graph_, layer_tensor(".conv.batch_norm.weight"));
        conv_bn_bias_ = read_float_tensor_by_name(artifact_dir_, graph_, layer_tensor(".conv.batch_norm.bias"));
        norm_ff2_weight_ = read_float_tensor_by_name(artifact_dir_, graph_, layer_tensor(".norm_feed_forward2.weight"));
        norm_ff2_bias_ = read_float_tensor_by_name(artifact_dir_, graph_, layer_tensor(".norm_feed_forward2.bias"));
        norm_out_weight_ = read_float_tensor_by_name(artifact_dir_, graph_, layer_tensor(".norm_out.weight"));
        norm_out_bias_ = read_float_tensor_by_name(artifact_dir_, graph_, layer_tensor(".norm_out.bias"));
        pos_bias_u_ = read_float_tensor_by_name(artifact_dir_, graph_, layer_tensor(".self_attn.pos_bias_u"));
        pos_bias_v_ = read_float_tensor_by_name(artifact_dir_, graph_, layer_tensor(".self_attn.pos_bias_v"));
        conv_pw1_weight_ = read_float_tensor_by_name(artifact_dir_, graph_, layer_tensor(".conv.pointwise_conv1.weight"));
        conv_dw_weight_ = read_float_tensor_by_name(artifact_dir_, graph_, layer_tensor(".conv.depthwise_conv.weight"));
        conv_pw2_weight_ = read_float_tensor_by_name(artifact_dir_, graph_, layer_tensor(".conv.pointwise_conv2.weight"));
        if (pos_bias_u_.size() != d_model_ || pos_bias_v_.size() != d_model_) {
            throw std::runtime_error("direct layer pos bias tensors must be [8,128]");
        }
        if (conv_pw1_weight_.size() != 2 * d_model_ * d_model_ || conv_dw_weight_.size() != d_model_ * conv_kernel_
            || conv_pw2_weight_.size() != d_model_ * d_model_) {
            throw std::runtime_error("direct layer conv weight size mismatch");
        }
        if (weight_mode_ == DirectWeightMode::Ffn1S4Ffn2Fp32AttnQKvOutPredequantizedConvFp16Storage
            || weight_mode_ == DirectWeightMode::Ffn1S4Ffn2Fp32AttnQKvOutPredequantizedConvFp16StorageKvFused
            || weight_mode_ == DirectWeightMode::Ffn1S4Ffn2Q4FusedAttnQKvOutPredequantizedConvFp16Storage) {
            conv_pw1_weight_f16_ = floats_to_f16_bits(conv_pw1_weight_);
            conv_dw_weight_f16_ = floats_to_f16_bits(conv_dw_weight_);
            conv_pw2_weight_f16_ = floats_to_f16_bits(conv_pw2_weight_);
            release_float_vector(conv_pw1_weight_);
            release_float_vector(conv_dw_weight_);
            release_float_vector(conv_pw2_weight_);
            conv_fp16_storage_ = true;
        }
    }

    const float* conv_pw1_weight_data(std::vector<float>& scratch) const {
        return materialize_conv_weight(conv_pw1_weight_, conv_pw1_weight_f16_, scratch);
    }

    const float* conv_dw_weight_data(std::vector<float>& scratch) const {
        return materialize_conv_weight(conv_dw_weight_, conv_dw_weight_f16_, scratch);
    }

    const float* conv_pw2_weight_data(std::vector<float>& scratch) const {
        return materialize_conv_weight(conv_pw2_weight_, conv_pw2_weight_f16_, scratch);
    }

    bool has_fused_kv_projection() const { return !kv_fused_dequant_.empty(); }

    void run_fused_kv_projection(const float* input, std::size_t rows, std::size_t cols, float* output) const {
        if (kv_fused_dequant_.empty()) {
            throw std::runtime_error("fused K/V projection requested but fused weights are unavailable");
        }
        if (cols != d_model_) {
            throw std::runtime_error("fused K/V projection input has unexpected width");
        }
        cblas_sgemm(
            CblasRowMajor,
            CblasNoTrans,
            CblasTrans,
            static_cast<int>(rows), static_cast<int>(2 * d_model_), static_cast<int>(cols),
            1.0F,
            input, static_cast<int>(cols),
            kv_fused_dequant_.data(), static_cast<int>(cols),
            0.0F,
            output, static_cast<int>(2 * d_model_));
    }

    void enable_vulkan_ffn_chains() {
        const char* mode_env = std::getenv("PARAKEET_NEMOTRON_VULKAN_FFN");
        const std::string_view mode = (mode_env != nullptr && *mode_env != '\0') ? std::string_view(mode_env) : std::string_view("both");
        const bool enable_ffn1 = mode != "ffn2";
        const bool enable_ffn2 = mode != "ffn1";
        if (enable_ffn1) {
            ff1_linear1_q4_fused_ = std::make_unique<Q4FusedLinear>(artifact_dir_, graph_label_, layer_node("/feed_forward1/linear1/MatMul_Q4"), 1);
            ff1_linear2_q4_fused_for_chain_ = std::make_unique<Q4FusedLinear>(artifact_dir_, graph_label_, layer_node("/feed_forward1/linear2/MatMul_Q4"), 1);
            ff1_vulkan_chain_ = std::make_unique<VulkanQ4FfnChain>(*ff1_linear1_q4_fused_, *ff1_linear2_q4_fused_for_chain_);
        }
        if (enable_ffn2) {
            ff2_linear1_q4_fused_ = std::make_unique<Q4FusedLinear>(artifact_dir_, graph_label_, layer_node("/feed_forward2/linear1/MatMul_Q4"), 1);
            ff2_linear2_q4_fused_for_chain_ = std::make_unique<Q4FusedLinear>(artifact_dir_, graph_label_, layer_node("/feed_forward2/linear2/MatMul_Q4"), 1);
            ff2_vulkan_chain_ = std::make_unique<VulkanQ4FfnChain>(*ff2_linear1_q4_fused_, *ff2_linear2_q4_fused_for_chain_);
        }
        vulkan_ffn_enabled_ = ff1_vulkan_chain_ != nullptr || ff2_vulkan_chain_ != nullptr;
    }

    void apply_weight_mode() {
        auto precompute_ffn = [&]() {
            ff1_linear1_.precompute_dequantized();
            ff1_linear2_.precompute_dequantized();
            ff2_linear1_.precompute_dequantized();
            ff2_linear2_.precompute_dequantized();
            precomputed_linears_ += 4;
        };
        auto precompute_qout = [&]() {
            q_linear_.precompute_dequantized();
            out_linear_.precompute_dequantized();
            precomputed_linears_ += 2;
        };
        auto precompute_out = [&]() {
            out_linear_.precompute_dequantized();
            ++precomputed_linears_;
        };
        auto precompute_kv = [&]() {
            k_linear_.precompute_dequantized();
            v_linear_.precompute_dequantized();
            precomputed_linears_ += 2;
        };
        auto fuse_precomputed_kv = [&]() {
            auto k = k_linear_.take_dequantized_storage();
            auto v = v_linear_.take_dequantized_storage();
            if (k.size() != d_model_ * d_model_ || v.size() != d_model_ * d_model_) {
                throw std::runtime_error("fused K/V projection expects dequantized K and V weights shaped [1024,1024]");
            }
            kv_fused_dequant_.resize(k.size() + v.size());
            std::copy(k.begin(), k.end(), kv_fused_dequant_.begin());
            std::copy(v.begin(), v.end(), kv_fused_dequant_.begin() + static_cast<std::ptrdiff_t>(k.size()));
        };
        auto make_mixed_s4_ffn1_fp32_ffn2 = [&]() {
            ff1_linear1_s4_ = std::make_unique<S4U8Linear>(artifact_dir_, graph_label_, layer_node("/feed_forward1/linear1/MatMul_Q4"));
            ff2_linear1_s4_ = std::make_unique<S4U8Linear>(artifact_dir_, graph_label_, layer_node("/feed_forward2/linear1/MatMul_Q4"));
            ff1_linear1_.release_packed_storage();
            ff2_linear1_.release_packed_storage();
            s4_u8_linears_ = 2;
            ff1_linear2_.precompute_dequantized();
            ff2_linear2_.precompute_dequantized();
            precomputed_linears_ += 2;
        };
        auto make_mixed_s4_ffn1_q4fused_ffn2 = [&]() {
            ff1_linear1_s4_ = std::make_unique<S4U8Linear>(artifact_dir_, graph_label_, layer_node("/feed_forward1/linear1/MatMul_Q4"));
            ff2_linear1_s4_ = std::make_unique<S4U8Linear>(artifact_dir_, graph_label_, layer_node("/feed_forward2/linear1/MatMul_Q4"));
            ff1_linear2_q4_fused_ = std::make_unique<Q4FusedLinear>(artifact_dir_, graph_label_, layer_node("/feed_forward1/linear2/MatMul_Q4"), 8);
            ff2_linear2_q4_fused_ = std::make_unique<Q4FusedLinear>(artifact_dir_, graph_label_, layer_node("/feed_forward2/linear2/MatMul_Q4"), 8);
            ff1_linear1_.release_packed_storage();
            ff2_linear1_.release_packed_storage();
            ff1_linear2_.release_packed_storage();
            ff2_linear2_.release_packed_storage();
            s4_u8_linears_ = 2;
        };
        auto make_qkvout_q4_fused = [&]() {
            q_linear_q4_fused_ = std::make_unique<Q4FusedLinear>(artifact_dir_, graph_label_, layer_node("/self_attn/linear_q/MatMul_Q4"), 4);
            k_linear_q4_fused_ = std::make_unique<Q4FusedLinear>(artifact_dir_, graph_label_, layer_node("/self_attn/linear_k/MatMul_Q4"), 8);
            v_linear_q4_fused_ = std::make_unique<Q4FusedLinear>(artifact_dir_, graph_label_, layer_node("/self_attn/linear_v/MatMul_Q4"), 8);
            out_linear_q4_fused_ = std::make_unique<Q4FusedLinear>(artifact_dir_, graph_label_, layer_node("/self_attn/linear_out/MatMul_Q4"), 4);
            q_linear_.release_packed_storage();
            k_linear_.release_packed_storage();
            v_linear_.release_packed_storage();
            out_linear_.release_packed_storage();
        };
        switch (weight_mode_) {
            case DirectWeightMode::AllPacked:
                return;
            case DirectWeightMode::AllPredequantized:
                precompute_ffn();
                pos_linear_.precompute_dequantized();
                ++precomputed_linears_;
                precompute_qout();
                precompute_kv();
                return;
            case DirectWeightMode::FfnPredequantized:
                precompute_ffn();
                return;
            case DirectWeightMode::FfnQOutPredequantized:
                precompute_ffn();
                precompute_qout();
                return;
            case DirectWeightMode::FfnQKvOutPredequantized:
                precompute_ffn();
                precompute_qout();
                precompute_kv();
                return;
            case DirectWeightMode::Ffn1S4Ffn2Fp32:
                make_mixed_s4_ffn1_fp32_ffn2();
                return;
            case DirectWeightMode::Ffn1S4Ffn2Fp32AttnKvOutPredequantized:
                make_mixed_s4_ffn1_fp32_ffn2();
                precompute_kv();
                precompute_out();
                return;
            case DirectWeightMode::Ffn1S4Ffn2Fp32AttnQKvOutPredequantized:
                make_mixed_s4_ffn1_fp32_ffn2();
                precompute_qout();
                precompute_kv();
                return;
            case DirectWeightMode::Ffn1S4Ffn2Fp32AttnQKvOutPredequantizedConvFp16Storage:
                make_mixed_s4_ffn1_fp32_ffn2();
                precompute_qout();
                precompute_kv();
                return;
            case DirectWeightMode::Ffn1S4Ffn2Fp32AttnQKvOutPredequantizedConvFp16StorageKvFused:
                make_mixed_s4_ffn1_fp32_ffn2();
                precompute_qout();
                precompute_kv();
                fuse_precomputed_kv();
                return;
            case DirectWeightMode::Ffn1S4Ffn2Q4FusedAttnQKvOutPredequantized:
                make_mixed_s4_ffn1_q4fused_ffn2();
                precompute_qout();
                precompute_kv();
                return;
            case DirectWeightMode::Ffn1S4Ffn2Q4FusedAttnQKvOutPredequantizedConvFp16Storage:
                make_mixed_s4_ffn1_q4fused_ffn2();
                precompute_qout();
                precompute_kv();
                return;
            case DirectWeightMode::Ffn1S4Ffn2Fp32AttnQKvOutQ4Fused:
                make_mixed_s4_ffn1_fp32_ffn2();
                make_qkvout_q4_fused();
                return;
        }
        throw std::runtime_error("unhandled direct weight mode");
    }

    static std::size_t vector_bytes(const std::vector<float>& values) {
        return values.size() * sizeof(float);
    }

    static std::size_t vector_bytes(const std::vector<std::uint16_t>& values) {
        return values.size() * sizeof(std::uint16_t);
    }

    static const float* materialize_conv_weight(
        const std::vector<float>& fp32,
        const std::vector<std::uint16_t>& fp16,
        std::vector<float>& scratch) {
        if (fp16.empty()) {
            return fp32.data();
        }
        scratch.resize(fp16.size());
        for (std::size_t i = 0; i < fp16.size(); ++i) {
            scratch[i] = f16_bits_to_float(fp16[i]);
        }
        return scratch.data();
    }

    template <typename T>
    static std::size_t optional_storage_bytes(const std::unique_ptr<T>& linear) {
        return linear ? linear->storage_bytes() : 0;
    }

    fs::path artifact_dir_;
    std::string graph_label_;
    std::string manifest_;
    std::string_view graph_;
    std::size_t layer_index_ = 0;
    DirectWeightMode weight_mode_ = DirectWeightMode::AllPacked;
    Int4Linear ff1_linear1_;
    Int4Linear ff1_linear2_;
    Int4Linear pos_linear_;
    Int4Linear q_linear_;
    Int4Linear k_linear_;
    Int4Linear v_linear_;
    Int4Linear out_linear_;
    Int4Linear ff2_linear1_;
    Int4Linear ff2_linear2_;
    std::unique_ptr<S4U8Linear> ff1_linear1_s4_;
    std::unique_ptr<S4U8Linear> ff2_linear1_s4_;
    std::unique_ptr<Q4FusedLinear> ff1_linear2_q4_fused_;
    std::unique_ptr<Q4FusedLinear> ff2_linear2_q4_fused_;
    std::unique_ptr<Q4FusedLinear> ff1_linear1_q4_fused_;
    std::unique_ptr<Q4FusedLinear> ff1_linear2_q4_fused_for_chain_;
    std::unique_ptr<Q4FusedLinear> ff2_linear1_q4_fused_;
    std::unique_ptr<Q4FusedLinear> ff2_linear2_q4_fused_for_chain_;
    std::unique_ptr<VulkanQ4FfnChain> ff1_vulkan_chain_;
    std::unique_ptr<VulkanQ4FfnChain> ff2_vulkan_chain_;
    bool vulkan_ffn_enabled_ = false;
    std::unique_ptr<Q4FusedLinear> q_linear_q4_fused_;
    std::unique_ptr<Q4FusedLinear> k_linear_q4_fused_;
    std::unique_ptr<Q4FusedLinear> v_linear_q4_fused_;
    std::unique_ptr<Q4FusedLinear> out_linear_q4_fused_;
    bool precompute_linears_ = false;
    int precomputed_linears_ = 0;
    int s4_u8_linears_ = 0;
    bool conv_fp16_storage_ = false;
    static constexpr std::size_t d_model_ = 1024;
    static constexpr std::size_t conv_kernel_ = 9;
    std::vector<float> norm_ff1_weight_, norm_ff1_bias_, norm_self_att_weight_, norm_self_att_bias_;
    std::vector<float> norm_conv_weight_, norm_conv_bias_, conv_bn_weight_, conv_bn_bias_;
    std::vector<float> norm_ff2_weight_, norm_ff2_bias_, norm_out_weight_, norm_out_bias_;
    std::vector<float> pos_bias_u_, pos_bias_v_;
    std::vector<float> conv_pw1_weight_, conv_dw_weight_, conv_pw2_weight_;
    std::vector<std::uint16_t> conv_pw1_weight_f16_, conv_dw_weight_f16_, conv_pw2_weight_f16_;
    std::vector<float> kv_fused_dequant_;
};

class DirectLayer0Experiment {
  public:
    DirectLayer0Experiment(
        std::string artifact_dir,
        std::string graph_label,
        bool precompute_linears = false,
        std::size_t layer_index = 0)
        : DirectLayer0Experiment(
              std::move(artifact_dir),
              std::move(graph_label),
              precompute_linears ? DirectWeightMode::AllPredequantized : DirectWeightMode::AllPacked,
              layer_index) {}

    DirectLayer0Experiment(
        std::string artifact_dir,
        std::string graph_label,
        std::string weight_mode,
        std::size_t layer_index = 0)
        : DirectLayer0Experiment(std::move(artifact_dir), std::move(graph_label), parse_direct_weight_mode(weight_mode), layer_index) {}

    DirectLayer0Experiment(
        std::string artifact_dir,
        std::string graph_label,
        DirectWeightMode weight_mode,
        std::size_t layer_index = 0)
        : DirectLayer0Experiment(std::make_shared<DirectLayerWeights>(
              std::move(artifact_dir), std::move(graph_label), weight_mode, layer_index)) {}

    explicit DirectLayer0Experiment(std::shared_ptr<const DirectLayerWeights> weights)
        : weights_(std::move(weights)) {
        if (!weights_) {
            throw std::runtime_error("DirectLayer0Experiment requires non-null shared weights");
        }
    }

    void set_pos_projection_cache_enabled(bool enabled) {
        pos_projection_cache_enabled_ = enabled;
        if (!enabled) {
            cached_pos_ptr_ = nullptr;
            cached_pos_len_ = 0;
        }
    }

    void set_projected_kv_cache_enabled(bool enabled) {
        projected_kv_cache_enabled_ = enabled;
        reset_projected_kv_cache();
    }

    void reset_projected_kv_cache() const {
        projected_kv_cache_valid_ = false;
        projected_kv_cache_len_ = 0;
    }

    py::dict info() const {
        py::dict result;
        result["graph_label"] = weights_->graph_label_;
        result["layer"] = weights_->layer_index_;
        result["direct_scope"] = "steady layer body: FFN1 + relative self-attention + conv module + FFN2 + final norm";
        result["precompute_linears"] = weights_->precompute_linears_;
        result["weight_mode"] = direct_weight_mode_label(weights_->weight_mode_);
        result["precomputed_linears"] = weights_->precomputed_linears_;
        result["s4_u8_linears"] = weights_->s4_u8_linears_;
        result["d_model"] = d_model_;
        result["heads"] = heads_;
        result["head_dim"] = head_dim_;
        result["linears"] = 9;
        result["uses_interpreter"] = false;
        return result;
    }

    py::dict run(
        py::array_t<float, py::array::c_style | py::array::forcecast> x,
        py::array_t<float, py::array::c_style | py::array::forcecast> pos_enc,
        py::array_t<float, py::array::c_style | py::array::forcecast> channel_cache,
        py::array_t<float, py::array::c_style | py::array::forcecast> time_cache,
        py::array_t<float, py::array::c_style | py::array::forcecast> attn_mask,
        py::array_t<float, py::array::c_style | py::array::forcecast> conv_mask) const {
        const auto x_info = x.request();
        const auto pos_info = pos_enc.request();
        const auto channel_info = channel_cache.request();
        const auto time_info = time_cache.request();
        const auto attn_info = attn_mask.request();
        const auto conv_info = conv_mask.request();
        if (x_info.ndim != 3 || static_cast<std::size_t>(x_info.shape[0]) != 1
            || static_cast<std::size_t>(x_info.shape[2]) != d_model_) {
            throw std::runtime_error("x must be shaped [1, T, 1024]");
        }
        if (pos_info.ndim != 3 || static_cast<std::size_t>(pos_info.shape[0]) != 1
            || static_cast<std::size_t>(pos_info.shape[2]) != d_model_) {
            throw std::runtime_error("pos_enc must be shaped [1, L, 1024]");
        }
        if (channel_info.ndim != 3 || static_cast<std::size_t>(channel_info.shape[0]) != 1
            || static_cast<std::size_t>(channel_info.shape[2]) != d_model_) {
            throw std::runtime_error("channel_cache must be shaped [1, C, 1024]");
        }
        if (time_info.ndim != 3 || static_cast<std::size_t>(time_info.shape[0]) != 1
            || static_cast<std::size_t>(time_info.shape[1]) != d_model_) {
            throw std::runtime_error("time_cache must be shaped [1, 1024, K]");
        }
        const std::size_t T = static_cast<std::size_t>(x_info.shape[1]);
        const std::size_t pos_len = static_cast<std::size_t>(pos_info.shape[1]);
        const std::size_t channel_len = static_cast<std::size_t>(channel_info.shape[1]);
        const std::size_t time_len = static_cast<std::size_t>(time_info.shape[2]);
        const std::size_t S = channel_len + T;
        if (attn_info.ndim != 3 || static_cast<std::size_t>(attn_info.shape[0]) != 1
            || static_cast<std::size_t>(attn_info.shape[1]) != T || static_cast<std::size_t>(attn_info.shape[2]) != S) {
            throw std::runtime_error("attn_mask must be shaped [1, T, channel_len + T]");
        }
        if (conv_info.ndim != 2 || static_cast<std::size_t>(conv_info.shape[0]) != 1
            || static_cast<std::size_t>(conv_info.shape[1]) != T) {
            throw std::runtime_error("conv_mask must be shaped [1, T]");
        }
        if (T > channel_len) {
            throw std::runtime_error("direct layer0 experiment expects T <= channel cache length");
        }
        if (pos_len < S + T - 1) {
            throw std::runtime_error("pos_enc is too short for relative attention shift");
        }

        const auto* x_ptr = static_cast<const float*>(x_info.ptr);
        const auto* pos_ptr = static_cast<const float*>(pos_info.ptr);
        const auto* channel_ptr = static_cast<const float*>(channel_info.ptr);
        const auto* time_ptr = static_cast<const float*>(time_info.ptr);
        const auto* attn_mask_ptr = static_cast<const float*>(attn_info.ptr);
        const auto* conv_mask_ptr = static_cast<const float*>(conv_info.ptr);
        const std::size_t TD = T * d_model_;
        const std::size_t SD = S * d_model_;

        norm_.resize(TD);
        hidden_.resize(T * ff_hidden_);
        activated_.resize(T * ff_hidden_);
        projected_.resize(TD);
        x1_.resize(TD);
        xnorm_.resize(TD);
        next_channel_.resize(channel_len * d_model_);
        kv_.resize(SD);
        q_.resize(TD);
        k_.resize(SD);
        v_.resize(SD);
        pos_.resize(pos_len * d_model_);
        scores_.resize(heads_ * T * S);
        probs_.resize(heads_ * T * S);
        context_.resize(TD);
        attn_out_.resize(TD);
        x2_.resize(TD);
        conv_norm_.resize(TD);
        pw1_.resize(T * 2 * d_model_);
        glu_.resize(TD);
        conv_cat_.resize(d_model_ * (time_len + T));
        next_time_.resize(d_model_ * time_len);
        dw_.resize(TD);
        bn_.resize(TD);
        conv_act_.resize(TD);
        conv_out_.resize(TD);
        x3_.resize(TD);
        x4_.resize(TD);
        output_.resize(TD);

        run_feed_forward(x_ptr, T, weights_->norm_ff1_weight_, weights_->norm_ff1_bias_, weights_->ff1_linear1_, weights_->ff1_linear1_s4_.get(), weights_->ff1_linear2_, weights_->ff1_linear2_q4_fused_.get(), weights_->ff1_vulkan_chain_.get(), x1_.data());
        apply_layer_norm_raw(x1_.data(), T, d_model_, weights_->norm_self_att_weight_, weights_->norm_self_att_bias_, epsilon_, xnorm_.data());
        make_attention_cache_inputs(xnorm_.data(), channel_ptr, T, channel_len, kv_.data(), next_channel_.data());
        run_projection(weights_->q_linear_, weights_->q_linear_q4_fused_.get(), xnorm_.data(), T, q_.data());
        run_kv_projections(kv_.data(), S);
        project_pos(pos_ptr, pos_len);
        run_attention(T, S, pos_len, attn_mask_ptr);
        run_projection(weights_->out_linear_, weights_->out_linear_q4_fused_.get(), context_.data(), T, attn_out_.data());
        for (std::size_t i = 0; i < TD; ++i) {
            x2_[i] = x1_[i] + attn_out_[i];
        }

        run_conv_module(x2_.data(), time_ptr, conv_mask_ptr, T, time_len, conv_out_.data(), next_time_.data());
        for (std::size_t i = 0; i < TD; ++i) {
            x3_[i] = x2_[i] + conv_out_[i];
        }

        run_feed_forward(x3_.data(), T, weights_->norm_ff2_weight_, weights_->norm_ff2_bias_, weights_->ff2_linear1_, weights_->ff2_linear1_s4_.get(), weights_->ff2_linear2_, weights_->ff2_linear2_q4_fused_.get(), weights_->ff2_vulkan_chain_.get(), x4_.data());
        apply_layer_norm_raw(x4_.data(), T, d_model_, weights_->norm_out_weight_, weights_->norm_out_bias_, epsilon_, output_.data());

        py::dict result;
        result["output"] = vector_to_array(output_, {1, T, d_model_});
        result["next_channel_cache"] = vector_to_array(next_channel_, {1, channel_len, d_model_});
        result["next_time_cache"] = vector_to_array(next_time_, {1, d_model_, time_len});
        result["after_ff1"] = vector_to_array(x1_, {1, T, d_model_});
        result["attn_context"] = vector_to_array(context_, {1, T, d_model_});
        result["attn_out"] = vector_to_array(attn_out_, {1, T, d_model_});
        result["after_attn"] = vector_to_array(x2_, {1, T, d_model_});
        result["after_conv"] = vector_to_array(x3_, {1, T, d_model_});
        return result;
    }

    py::dict benchmark(
        py::array_t<float, py::array::c_style | py::array::forcecast> x,
        py::array_t<float, py::array::c_style | py::array::forcecast> pos_enc,
        py::array_t<float, py::array::c_style | py::array::forcecast> channel_cache,
        py::array_t<float, py::array::c_style | py::array::forcecast> time_cache,
        py::array_t<float, py::array::c_style | py::array::forcecast> attn_mask,
        py::array_t<float, py::array::c_style | py::array::forcecast> conv_mask,
        int iterations = 20,
        int warmup = 3) const {
        if (iterations <= 0 || warmup < 0) {
            throw std::runtime_error("benchmark iterations must be > 0 and warmup must be >= 0");
        }
        const auto x_info = x.request();
        const auto pos_info = pos_enc.request();
        const auto channel_info = channel_cache.request();
        const auto time_info = time_cache.request();
        const auto attn_info = attn_mask.request();
        const auto conv_info = conv_mask.request();
        if (x_info.ndim != 3 || static_cast<std::size_t>(x_info.shape[0]) != 1
            || static_cast<std::size_t>(x_info.shape[2]) != d_model_) {
            throw std::runtime_error("x must be shaped [1, T, 1024]");
        }
        if (pos_info.ndim != 3 || static_cast<std::size_t>(pos_info.shape[0]) != 1
            || static_cast<std::size_t>(pos_info.shape[2]) != d_model_) {
            throw std::runtime_error("pos_enc must be shaped [1, L, 1024]");
        }
        if (channel_info.ndim != 3 || static_cast<std::size_t>(channel_info.shape[0]) != 1
            || static_cast<std::size_t>(channel_info.shape[2]) != d_model_) {
            throw std::runtime_error("channel_cache must be shaped [1, C, 1024]");
        }
        if (time_info.ndim != 3 || static_cast<std::size_t>(time_info.shape[0]) != 1
            || static_cast<std::size_t>(time_info.shape[1]) != d_model_) {
            throw std::runtime_error("time_cache must be shaped [1, 1024, K]");
        }
        const std::size_t T = static_cast<std::size_t>(x_info.shape[1]);
        const std::size_t pos_len = static_cast<std::size_t>(pos_info.shape[1]);
        const std::size_t channel_len = static_cast<std::size_t>(channel_info.shape[1]);
        const std::size_t time_len = static_cast<std::size_t>(time_info.shape[2]);
        const std::size_t S = channel_len + T;
        if (attn_info.ndim != 3 || static_cast<std::size_t>(attn_info.shape[0]) != 1
            || static_cast<std::size_t>(attn_info.shape[1]) != T || static_cast<std::size_t>(attn_info.shape[2]) != S) {
            throw std::runtime_error("attn_mask must be shaped [1, T, channel_len + T]");
        }
        if (conv_info.ndim != 2 || static_cast<std::size_t>(conv_info.shape[0]) != 1
            || static_cast<std::size_t>(conv_info.shape[1]) != T) {
            throw std::runtime_error("conv_mask must be shaped [1, T]");
        }
        if (T > channel_len) {
            throw std::runtime_error("direct layer0 experiment expects T <= channel cache length");
        }
        if (pos_len < S + T - 1) {
            throw std::runtime_error("pos_enc is too short for relative attention shift");
        }
        const auto* x_ptr = static_cast<const float*>(x_info.ptr);
        const auto* pos_ptr = static_cast<const float*>(pos_info.ptr);
        const auto* channel_ptr = static_cast<const float*>(channel_info.ptr);
        const auto* time_ptr = static_cast<const float*>(time_info.ptr);
        const auto* attn_mask_ptr = static_cast<const float*>(attn_info.ptr);
        const auto* conv_mask_ptr = static_cast<const float*>(conv_info.ptr);
        const std::size_t TD = T * d_model_;
        const std::size_t SD = S * d_model_;

        auto compute_once = [&]() {
            norm_.resize(TD);
            hidden_.resize(T * ff_hidden_);
            activated_.resize(T * ff_hidden_);
            projected_.resize(TD);
            x1_.resize(TD);
            xnorm_.resize(TD);
            next_channel_.resize(channel_len * d_model_);
            kv_.resize(SD);
            q_.resize(TD);
            k_.resize(SD);
            v_.resize(SD);
            pos_.resize(pos_len * d_model_);
            scores_.resize(heads_ * T * S);
            probs_.resize(heads_ * T * S);
            context_.resize(TD);
            attn_out_.resize(TD);
            x2_.resize(TD);
            conv_norm_.resize(TD);
            pw1_.resize(T * 2 * d_model_);
            glu_.resize(TD);
            conv_cat_.resize(d_model_ * (time_len + T));
            next_time_.resize(d_model_ * time_len);
            dw_.resize(TD);
            bn_.resize(TD);
            conv_act_.resize(TD);
            conv_out_.resize(TD);
            x3_.resize(TD);
            x4_.resize(TD);
            output_.resize(TD);

            run_feed_forward(x_ptr, T, weights_->norm_ff1_weight_, weights_->norm_ff1_bias_, weights_->ff1_linear1_, weights_->ff1_linear1_s4_.get(), weights_->ff1_linear2_, weights_->ff1_linear2_q4_fused_.get(), weights_->ff1_vulkan_chain_.get(), x1_.data());
            apply_layer_norm_raw(x1_.data(), T, d_model_, weights_->norm_self_att_weight_, weights_->norm_self_att_bias_, epsilon_, xnorm_.data());
            make_attention_cache_inputs(xnorm_.data(), channel_ptr, T, channel_len, kv_.data(), next_channel_.data());
            run_projection(weights_->q_linear_, weights_->q_linear_q4_fused_.get(), xnorm_.data(), T, q_.data());
            run_kv_projections(kv_.data(), S);
            project_pos(pos_ptr, pos_len);
            run_attention(T, S, pos_len, attn_mask_ptr);
            run_projection(weights_->out_linear_, weights_->out_linear_q4_fused_.get(), context_.data(), T, attn_out_.data());
            for (std::size_t i = 0; i < TD; ++i) {
                x2_[i] = x1_[i] + attn_out_[i];
            }
            run_conv_module(x2_.data(), time_ptr, conv_mask_ptr, T, time_len, conv_out_.data(), next_time_.data());
            for (std::size_t i = 0; i < TD; ++i) {
                x3_[i] = x2_[i] + conv_out_[i];
            }
            run_feed_forward(x3_.data(), T, weights_->norm_ff2_weight_, weights_->norm_ff2_bias_, weights_->ff2_linear1_, weights_->ff2_linear1_s4_.get(), weights_->ff2_linear2_, weights_->ff2_linear2_q4_fused_.get(), weights_->ff2_vulkan_chain_.get(), x4_.data());
            apply_layer_norm_raw(x4_.data(), T, d_model_, weights_->norm_out_weight_, weights_->norm_out_bias_, epsilon_, output_.data());
        };

        for (int i = 0; i < warmup; ++i) {
            compute_once();
        }
        std::vector<double> samples_ms;
        samples_ms.reserve(static_cast<std::size_t>(iterations));
        double total_ms = 0.0;
        double min_ms = std::numeric_limits<double>::infinity();
        double max_ms = 0.0;
        for (int i = 0; i < iterations; ++i) {
            const auto start = std::chrono::steady_clock::now();
            compute_once();
            const auto end = std::chrono::steady_clock::now();
            const double elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();
            samples_ms.push_back(elapsed_ms);
            total_ms += elapsed_ms;
            min_ms = std::min(min_ms, elapsed_ms);
            max_ms = std::max(max_ms, elapsed_ms);
        }
        py::dict result;
        result["iterations"] = iterations;
        result["warmup"] = warmup;
        result["mean_ms"] = total_ms / static_cast<double>(iterations);
        result["min_ms"] = min_ms;
        result["max_ms"] = max_ms;
        result["samples_ms"] = samples_ms;
        result["precompute_linears"] = weights_->precompute_linears_;
        result["weight_mode"] = direct_weight_mode_label(weights_->weight_mode_);
        result["precomputed_linears"] = weights_->precomputed_linears_;
        result["blas_backend"] = NEMOTRON_INT4_BLAS_BACKEND;
        return result;
    }


    py::dict profile(
        py::array_t<float, py::array::c_style | py::array::forcecast> x,
        py::array_t<float, py::array::c_style | py::array::forcecast> pos_enc,
        py::array_t<float, py::array::c_style | py::array::forcecast> channel_cache,
        py::array_t<float, py::array::c_style | py::array::forcecast> time_cache,
        py::array_t<float, py::array::c_style | py::array::forcecast> attn_mask,
        py::array_t<float, py::array::c_style | py::array::forcecast> conv_mask,
        int iterations = 5,
        int warmup = 1) const {
        if (iterations <= 0 || warmup < 0) {
            throw std::runtime_error("profile iterations must be > 0 and warmup must be >= 0");
        }
        const auto x_info = x.request();
        const auto pos_info = pos_enc.request();
        const auto channel_info = channel_cache.request();
        const auto time_info = time_cache.request();
        const auto attn_info = attn_mask.request();
        const auto conv_info = conv_mask.request();
        if (x_info.ndim != 3 || static_cast<std::size_t>(x_info.shape[0]) != 1
            || static_cast<std::size_t>(x_info.shape[2]) != d_model_) {
            throw std::runtime_error("x must be shaped [1, T, 1024]");
        }
        if (pos_info.ndim != 3 || static_cast<std::size_t>(pos_info.shape[0]) != 1
            || static_cast<std::size_t>(pos_info.shape[2]) != d_model_) {
            throw std::runtime_error("pos_enc must be shaped [1, L, 1024]");
        }
        if (channel_info.ndim != 3 || static_cast<std::size_t>(channel_info.shape[0]) != 1
            || static_cast<std::size_t>(channel_info.shape[2]) != d_model_) {
            throw std::runtime_error("channel_cache must be shaped [1, C, 1024]");
        }
        if (time_info.ndim != 3 || static_cast<std::size_t>(time_info.shape[0]) != 1
            || static_cast<std::size_t>(time_info.shape[1]) != d_model_) {
            throw std::runtime_error("time_cache must be shaped [1, 1024, K]");
        }
        const std::size_t T = static_cast<std::size_t>(x_info.shape[1]);
        const std::size_t pos_len = static_cast<std::size_t>(pos_info.shape[1]);
        const std::size_t channel_len = static_cast<std::size_t>(channel_info.shape[1]);
        const std::size_t time_len = static_cast<std::size_t>(time_info.shape[2]);
        const std::size_t S = channel_len + T;
        if (attn_info.ndim != 3 || static_cast<std::size_t>(attn_info.shape[0]) != 1
            || static_cast<std::size_t>(attn_info.shape[1]) != T || static_cast<std::size_t>(attn_info.shape[2]) != S) {
            throw std::runtime_error("attn_mask must be shaped [1, T, channel_len + T]");
        }
        if (conv_info.ndim != 2 || static_cast<std::size_t>(conv_info.shape[0]) != 1
            || static_cast<std::size_t>(conv_info.shape[1]) != T) {
            throw std::runtime_error("conv_mask must be shaped [1, T]");
        }
        if (T > channel_len) {
            throw std::runtime_error("direct layer profile expects T <= channel cache length");
        }
        if (pos_len < S + T - 1) {
            throw std::runtime_error("pos_enc is too short for relative attention shift");
        }
        const auto* x_ptr = static_cast<const float*>(x_info.ptr);
        const auto* pos_ptr = static_cast<const float*>(pos_info.ptr);
        const auto* channel_ptr = static_cast<const float*>(channel_info.ptr);
        const auto* time_ptr = static_cast<const float*>(time_info.ptr);
        const auto* attn_mask_ptr = static_cast<const float*>(attn_info.ptr);
        const auto* conv_mask_ptr = static_cast<const float*>(conv_info.ptr);
        const std::size_t TD = T * d_model_;
        const std::size_t SD = S * d_model_;

        std::array<double, 12> totals{};
        auto run_once_profiled = [&]() {
            auto mark = std::chrono::steady_clock::now();
            auto add = [&](std::size_t slot) {
                const auto now = std::chrono::steady_clock::now();
                totals[slot] += std::chrono::duration<double, std::milli>(now - mark).count();
                mark = now;
            };
            norm_.resize(TD);
            hidden_.resize(T * ff_hidden_);
            activated_.resize(T * ff_hidden_);
            projected_.resize(TD);
            x1_.resize(TD);
            xnorm_.resize(TD);
            next_channel_.resize(channel_len * d_model_);
            kv_.resize(SD);
            q_.resize(TD);
            k_.resize(SD);
            v_.resize(SD);
            pos_.resize(pos_len * d_model_);
            scores_.resize(heads_ * T * S);
            probs_.resize(heads_ * T * S);
            context_.resize(TD);
            attn_out_.resize(TD);
            x2_.resize(TD);
            conv_norm_.resize(TD);
            pw1_.resize(T * 2 * d_model_);
            glu_.resize(TD);
            conv_cat_.resize(d_model_ * (time_len + T));
            next_time_.resize(d_model_ * time_len);
            dw_.resize(TD);
            bn_.resize(TD);
            conv_act_.resize(TD);
            conv_out_.resize(TD);
            x3_.resize(TD);
            x4_.resize(TD);
            output_.resize(TD);
            add(0);

            run_feed_forward(
                x_ptr, T, weights_->norm_ff1_weight_, weights_->norm_ff1_bias_, weights_->ff1_linear1_,
                weights_->ff1_linear1_s4_.get(), weights_->ff1_linear2_, weights_->ff1_linear2_q4_fused_.get(), weights_->ff1_vulkan_chain_.get(), x1_.data());
            add(1);
            apply_layer_norm_raw(
                x1_.data(), T, d_model_, weights_->norm_self_att_weight_, weights_->norm_self_att_bias_, epsilon_,
                xnorm_.data());
            make_attention_cache_inputs(xnorm_.data(), channel_ptr, T, channel_len, kv_.data(), next_channel_.data());
            add(2);
            run_projection(weights_->q_linear_, weights_->q_linear_q4_fused_.get(), xnorm_.data(), T, q_.data());
            add(3);
            const auto kv_start = std::chrono::steady_clock::now();
            run_kv_projections(kv_.data(), S);
            const auto kv_end = std::chrono::steady_clock::now();
            const double kv_ms = std::chrono::duration<double, std::milli>(kv_end - kv_start).count();
            totals[4] += kv_ms * 0.5;
            totals[5] += kv_ms * 0.5;
            mark = kv_end;
            project_pos(pos_ptr, pos_len);
            add(6);
            run_attention(T, S, pos_len, attn_mask_ptr);
            add(7);
            run_projection(weights_->out_linear_, weights_->out_linear_q4_fused_.get(), context_.data(), T, attn_out_.data());
            for (std::size_t i = 0; i < TD; ++i) {
                x2_[i] = x1_[i] + attn_out_[i];
            }
            add(8);
            run_conv_module(x2_.data(), time_ptr, conv_mask_ptr, T, time_len, conv_out_.data(), next_time_.data());
            for (std::size_t i = 0; i < TD; ++i) {
                x3_[i] = x2_[i] + conv_out_[i];
            }
            add(9);
            run_feed_forward(
                x3_.data(), T, weights_->norm_ff2_weight_, weights_->norm_ff2_bias_, weights_->ff2_linear1_,
                weights_->ff2_linear1_s4_.get(), weights_->ff2_linear2_, weights_->ff2_linear2_q4_fused_.get(), weights_->ff2_vulkan_chain_.get(), x4_.data());
            add(10);
            apply_layer_norm_raw(x4_.data(), T, d_model_, weights_->norm_out_weight_, weights_->norm_out_bias_, epsilon_, output_.data());
            add(11);
        };

        for (int i = 0; i < warmup; ++i) {
            run_once_profiled();
        }
        totals.fill(0.0);
        const auto total_start = std::chrono::steady_clock::now();
        for (int i = 0; i < iterations; ++i) {
            run_once_profiled();
        }
        const auto total_end = std::chrono::steady_clock::now();
        const double total_ms = std::chrono::duration<double, std::milli>(total_end - total_start).count();
        const double denom = static_cast<double>(iterations);
        py::dict phases;
        phases["scratch_resize_ms"] = totals[0] / denom;
        phases["ffn1_ms"] = totals[1] / denom;
        phases["attn_norm_cache_ms"] = totals[2] / denom;
        phases["attn_q_ms"] = totals[3] / denom;
        phases["attn_k_ms"] = totals[4] / denom;
        phases["attn_v_ms"] = totals[5] / denom;
        phases["attn_pos_ms"] = totals[6] / denom;
        phases["attn_core_ms"] = totals[7] / denom;
        phases["attn_out_residual_ms"] = totals[8] / denom;
        phases["conv_module_ms"] = totals[9] / denom;
        phases["ffn2_ms"] = totals[10] / denom;
        phases["final_norm_ms"] = totals[11] / denom;
        py::dict result;
        result["iterations"] = iterations;
        result["warmup"] = warmup;
        result["mean_ms"] = total_ms / denom;
        result["phases_ms"] = phases;
        result["weight_mode"] = direct_weight_mode_label(weights_->weight_mode_);
        result["layer"] = weights_->layer_index_;
        result["T"] = T;
        result["S"] = S;
        result["pos_len"] = pos_len;
        result["blas_backend"] = NEMOTRON_INT4_BLAS_BACKEND;
        return result;
    }

    void run_raw(
        const float* x_ptr,
        const float* pos_ptr,
        const float* channel_ptr,
        const float* time_ptr,
        const float* attn_mask_ptr,
        const float* conv_mask_ptr,
        std::size_t T,
        std::size_t pos_len,
        std::size_t channel_len,
        std::size_t time_len,
        float* output_ptr,
        float* next_channel_ptr,
        float* next_time_ptr,
        std::array<double, 14>* phase_ms = nullptr,
        std::array<double, 8>* conv_phase_ms = nullptr) const {
        const std::size_t S = channel_len + T;
        if (T > channel_len) {
            throw std::runtime_error("direct layer experiment expects T <= channel cache length");
        }
        if (pos_len < S + T - 1) {
            throw std::runtime_error("pos_enc is too short for relative attention shift");
        }
        const std::size_t TD = T * d_model_;
        const std::size_t SD = S * d_model_;

        auto mark = std::chrono::steady_clock::now();
        auto add = [&](std::size_t slot) {
            if (phase_ms == nullptr) return;
            const auto now = std::chrono::steady_clock::now();
            (*phase_ms)[slot] += std::chrono::duration<double, std::milli>(now - mark).count();
            mark = now;
        };

        norm_.resize(TD);
        hidden_.resize(T * ff_hidden_);
        activated_.resize(T * ff_hidden_);
        projected_.resize(TD);
        x1_.resize(TD);
        xnorm_.resize(TD);
        next_channel_.resize(channel_len * d_model_);
        kv_.resize(SD);
        q_.resize(TD);
        k_.resize(SD);
        v_.resize(SD);
        pos_.resize(pos_len * d_model_);
        scores_.resize(heads_ * T * S);
        probs_.resize(heads_ * T * S);
        context_.resize(TD);
        attn_out_.resize(TD);
        x2_.resize(TD);
        conv_norm_.resize(TD);
        pw1_.resize(T * 2 * d_model_);
        glu_.resize(TD);
        conv_cat_.resize(d_model_ * (time_len + T));
        next_time_.resize(d_model_ * time_len);
        dw_.resize(TD);
        bn_.resize(TD);
        conv_act_.resize(TD);
        conv_out_.resize(TD);
        x3_.resize(TD);
        x4_.resize(TD);
        output_.resize(TD);
        add(0);

        run_feed_forward(x_ptr, T, weights_->norm_ff1_weight_, weights_->norm_ff1_bias_, weights_->ff1_linear1_, weights_->ff1_linear1_s4_.get(), weights_->ff1_linear2_, weights_->ff1_linear2_q4_fused_.get(), weights_->ff1_vulkan_chain_.get(), x1_.data());
        add(1);
        apply_layer_norm_raw(x1_.data(), T, d_model_, weights_->norm_self_att_weight_, weights_->norm_self_att_bias_, epsilon_, xnorm_.data());
        make_attention_cache_inputs(xnorm_.data(), channel_ptr, T, channel_len, kv_.data(), next_channel_.data());
        add(2);
        run_projection(weights_->q_linear_, weights_->q_linear_q4_fused_.get(), xnorm_.data(), T, q_.data());
        add(3);
        const auto kv_start = std::chrono::steady_clock::now();
        run_kv_projections_with_cache(kv_.data(), xnorm_.data(), T, S, channel_len);
        const auto kv_end = std::chrono::steady_clock::now();
        if (phase_ms != nullptr) {
            const double kv_ms = std::chrono::duration<double, std::milli>(kv_end - kv_start).count();
            (*phase_ms)[4] += kv_ms * 0.5;
            (*phase_ms)[5] += kv_ms * 0.5;
        }
        mark = kv_end;
        project_pos(pos_ptr, pos_len);
        add(6);
        run_attention(T, S, pos_len, attn_mask_ptr);
        add(7);
        run_projection(weights_->out_linear_, weights_->out_linear_q4_fused_.get(), context_.data(), T, attn_out_.data());
        for (std::size_t i = 0; i < TD; ++i) {
            x2_[i] = x1_[i] + attn_out_[i];
        }
        add(8);
        run_conv_module(x2_.data(), time_ptr, conv_mask_ptr, T, time_len, conv_out_.data(), next_time_.data(), conv_phase_ms);
        for (std::size_t i = 0; i < TD; ++i) {
            x3_[i] = x2_[i] + conv_out_[i];
        }
        add(9);
        run_feed_forward(x3_.data(), T, weights_->norm_ff2_weight_, weights_->norm_ff2_bias_, weights_->ff2_linear1_, weights_->ff2_linear1_s4_.get(), weights_->ff2_linear2_, weights_->ff2_linear2_q4_fused_.get(), weights_->ff2_vulkan_chain_.get(), x4_.data());
        add(10);
        apply_layer_norm_raw(x4_.data(), T, d_model_, weights_->norm_out_weight_, weights_->norm_out_bias_, epsilon_, output_.data());
        add(11);

        std::copy(output_.begin(), output_.end(), output_ptr);
        std::copy(next_channel_.begin(), next_channel_.end(), next_channel_ptr);
        std::copy(next_time_.begin(), next_time_.end(), next_time_ptr);
        add(12);
    }

  private:
    py::array_t<float> vector_to_array(const std::vector<float>& values, const std::vector<std::size_t>& shape) const {
        std::vector<py::ssize_t> py_shape;
        py_shape.reserve(shape.size());
        for (const auto dim : shape) {
            py_shape.push_back(static_cast<py::ssize_t>(dim));
        }
        py::array_t<float> out(py_shape);
        const auto info = out.request();
        std::copy(values.begin(), values.end(), static_cast<float*>(info.ptr));
        return out;
    }

    void run_projection(const Int4Linear& linear, const Q4FusedLinear* fused, const float* input, std::size_t rows, float* output) const {
        if (fused != nullptr) {
            fused->run_into(input, rows, d_model_, output);
        } else {
            linear.run_into(input, rows, d_model_, output);
        }
    }

    void run_kv_projections(const float* input, std::size_t rows) const {
        run_kv_projections_into(input, rows, k_.data(), v_.data());
    }

    void run_kv_projections_into(const float* input, std::size_t rows, float* k_output, float* v_output) const {
        if (weights_->has_fused_kv_projection()) {
            kv_fused_.resize(rows * 2 * d_model_);
            weights_->run_fused_kv_projection(input, rows, d_model_, kv_fused_.data());
            for (std::size_t row = 0; row < rows; ++row) {
                std::copy(
                    kv_fused_.data() + row * 2 * d_model_,
                    kv_fused_.data() + row * 2 * d_model_ + d_model_,
                    k_output + row * d_model_);
                std::copy(
                    kv_fused_.data() + row * 2 * d_model_ + d_model_,
                    kv_fused_.data() + (row + 1) * 2 * d_model_,
                    v_output + row * d_model_);
            }
        } else {
            run_projection(weights_->k_linear_, weights_->k_linear_q4_fused_.get(), input, rows, k_output);
            run_projection(weights_->v_linear_, weights_->v_linear_q4_fused_.get(), input, rows, v_output);
        }
    }

    void run_kv_projections_with_cache(
        const float* full_input,
        const float* new_input,
        std::size_t T,
        std::size_t S,
        std::size_t channel_len) const {
        if (projected_kv_cache_enabled_ && projected_kv_cache_valid_ && projected_kv_cache_len_ == channel_len) {
            std::copy(projected_k_cache_.begin(), projected_k_cache_.end(), k_.data());
            std::copy(projected_v_cache_.begin(), projected_v_cache_.end(), v_.data());
            run_kv_projections_into(new_input, T, k_.data() + channel_len * d_model_, v_.data() + channel_len * d_model_);
        } else {
            run_kv_projections(full_input, S);
        }
        if (projected_kv_cache_enabled_) {
            const std::size_t projected_cache_size = channel_len * d_model_;
            projected_k_cache_.resize(projected_cache_size);
            projected_v_cache_.resize(projected_cache_size);
            std::copy(k_.data() + T * d_model_, k_.data() + (T + channel_len) * d_model_, projected_k_cache_.data());
            std::copy(v_.data() + T * d_model_, v_.data() + (T + channel_len) * d_model_, projected_v_cache_.data());
            projected_kv_cache_valid_ = true;
            projected_kv_cache_len_ = channel_len;
        }
    }

    void run_feed_forward(
        const float* input,
        std::size_t rows,
        const std::vector<float>& norm_weight,
        const std::vector<float>& norm_bias,
        const Int4Linear& linear1,
        const S4U8Linear* linear1_s4,
        const Int4Linear& linear2,
        const Q4FusedLinear* linear2_q4_fused,
        const VulkanQ4FfnChain* vulkan_chain,
        float* output) const {
        const std::size_t TD = rows * d_model_;
        apply_layer_norm_raw(input, rows, d_model_, norm_weight, norm_bias, epsilon_, norm_.data());
        if (vulkan_chain != nullptr) {
            vulkan_chain->run_into(norm_.data(), rows, d_model_, projected_.data());
        } else {
            if (linear1_s4 != nullptr) {
                linear1_s4->run_into(norm_.data(), rows, d_model_, hidden_.data());
            } else {
                linear1.run_into(norm_.data(), rows, d_model_, hidden_.data());
            }
            for (std::size_t i = 0; i < rows * ff_hidden_; ++i) {
                const float v = hidden_[i];
                activated_[i] = v / (1.0F + std::exp(-v));
            }
            if (linear2_q4_fused != nullptr) {
                linear2_q4_fused->run_into(activated_.data(), rows, ff_hidden_, projected_.data());
            } else {
                linear2.run_into(activated_.data(), rows, ff_hidden_, projected_.data());
            }
        }
        for (std::size_t i = 0; i < TD; ++i) {
            output[i] = input[i] + 0.5F * projected_[i];
        }
    }

    void make_attention_cache_inputs(
        const float* xnorm,
        const float* channel_cache,
        std::size_t T,
        std::size_t channel_len,
        float* kv,
        float* next_channel) const {
        const std::size_t keep = channel_len - T;
        std::copy(channel_cache, channel_cache + channel_len * d_model_, kv);
        std::copy(xnorm, xnorm + T * d_model_, kv + channel_len * d_model_);
        std::copy(channel_cache + T * d_model_, channel_cache + channel_len * d_model_, next_channel);
        std::copy(xnorm, xnorm + T * d_model_, next_channel + keep * d_model_);
    }

    void project_pos(const float* pos_ptr, std::size_t pos_len) const {
        const std::size_t count = pos_len * d_model_;
        pos_.resize(count);
        if (pos_projection_cache_enabled_ && cached_pos_ptr_ == pos_ptr && cached_pos_len_ == pos_len) {
            // pos_ is per-layer scratch and run_attention only reads it. On a cache
            // hit, it already contains this immutable projected-pos tensor from the
            // first miss, so avoid copying/storing a duplicate ~0.46 MiB/layer.
            return;
        }
        weights_->pos_linear_.run_into(pos_ptr, pos_len, d_model_, pos_.data());
        if (pos_projection_cache_enabled_) {
            cached_pos_ptr_ = pos_ptr;
            cached_pos_len_ = pos_len;
        }
    }

    void run_attention(std::size_t T, std::size_t S, std::size_t /*pos_len*/, const float* attn_mask) const {
        const float inv_scale = 1.0F / std::sqrt(static_cast<float>(head_dim_));
        // head_dim_ is 128 (multiple of 8): vectorize the d-reduction with AVX2+FMA.
        for (std::size_t h = 0; h < heads_; ++h) {
            const float* pos_bias_u = weights_->pos_bias_u_.data() + h * head_dim_;
            const float* pos_bias_v = weights_->pos_bias_v_.data() + h * head_dim_;
            for (std::size_t t = 0; t < T; ++t) {
                const float* q_base = q_.data() + t * d_model_ + h * head_dim_;
                float row_max = -std::numeric_limits<float>::infinity();
                for (std::size_t s = 0; s < S; ++s) {
                    const float* k_base = k_.data() + s * d_model_ + h * head_dim_;
                    const std::size_t pos_index = s + T - 1 - t;
                    const float* pos_base = pos_.data() + pos_index * d_model_ + h * head_dim_;
                    __m256 acc_content = _mm256_setzero_ps();
                    __m256 acc_rel = _mm256_setzero_ps();
                    for (std::size_t d = 0; d < head_dim_; d += 8) {
                        const __m256 qv = _mm256_loadu_ps(q_base + d);
                        const __m256 kvec = _mm256_loadu_ps(k_base + d);
                        const __m256 posvec = _mm256_loadu_ps(pos_base + d);
                        const __m256 u = _mm256_loadu_ps(pos_bias_u + d);
                        const __m256 v = _mm256_loadu_ps(pos_bias_v + d);
                        acc_content = _mm256_fmadd_ps(_mm256_add_ps(qv, u), kvec, acc_content);
                        acc_rel = _mm256_fmadd_ps(_mm256_add_ps(qv, v), posvec, acc_rel);
                    }
                    const float content = horizontal_sum_8(acc_content);
                    const float rel = horizontal_sum_8(acc_rel);
                    float score = (content + rel) * inv_scale;
                    if (attn_mask[t * S + s] != 0.0F) {
                        score = -10000.0F;
                    }
                    scores_[(h * T + t) * S + s] = score;
                    row_max = std::max(row_max, score);
                }
                float denom = 0.0F;
                for (std::size_t s = 0; s < S; ++s) {
                    float p = std::exp(scores_[(h * T + t) * S + s] - row_max);
                    if (attn_mask[t * S + s] != 0.0F) {
                        p = 0.0F;
                    }
                    probs_[(h * T + t) * S + s] = p;
                    denom += p;
                }
                const float inv_denom = denom == 0.0F ? 0.0F : 1.0F / denom;
                for (std::size_t s = 0; s < S; ++s) {
                    probs_[(h * T + t) * S + s] *= inv_denom;
                }
            }
        }
        std::fill(context_.begin(), context_.end(), 0.0F);
        // Context: context[t,h,d] = sum_s probs[h,t,s] * v[s,h,d]. Vectorize over d (8 wide).
        // head_dim_ is 128 (multiple of 8): accumulate 16 AVX lanes per (t,h).
        for (std::size_t t = 0; t < T; ++t) {
            for (std::size_t h = 0; h < heads_; ++h) {
                const float* probs_row = probs_.data() + (h * T + t) * S;
                float* ctx_row = context_.data() + t * d_model_ + h * head_dim_;
                for (std::size_t d8 = 0; d8 < head_dim_; d8 += 8) {
                    __m256 acc = _mm256_setzero_ps();
                    for (std::size_t s = 0; s < S; ++s) {
                        const __m256 pv = _mm256_set1_ps(probs_row[s]);
                        const float* v_base = v_.data() + s * d_model_ + h * head_dim_;
                        acc = _mm256_fmadd_ps(pv, _mm256_loadu_ps(v_base + d8), acc);
                    }
                    _mm256_storeu_ps(ctx_row + d8, acc);
                }
            }
        }
    }

    void run_conv_module(
        const float* input,
        const float* time_cache,
        const float* conv_mask,
        std::size_t T,
        std::size_t time_len,
        float* output,
        float* next_time,
        std::array<double, 8>* conv_phase_ms = nullptr) const {
        auto mark = std::chrono::steady_clock::now();
        auto add = [&](std::size_t slot) {
            if (conv_phase_ms == nullptr) return;
            const auto now = std::chrono::steady_clock::now();
            (*conv_phase_ms)[slot] += std::chrono::duration<double, std::milli>(now - mark).count();
            mark = now;
        };
        apply_layer_norm_raw(input, T, d_model_, weights_->norm_conv_weight_, weights_->norm_conv_bias_, epsilon_, conv_norm_.data());
        add(0);
        std::vector<float> conv_pw1_weight_scratch;
        std::vector<float> conv_dw_weight_scratch;
        std::vector<float> conv_pw2_weight_scratch;
        const float* conv_pw1_weight = weights_->conv_pw1_weight_data(conv_pw1_weight_scratch);
        const float* conv_dw_weight = weights_->conv_dw_weight_data(conv_dw_weight_scratch);
        const float* conv_pw2_weight = weights_->conv_pw2_weight_data(conv_pw2_weight_scratch);
        add(1);
        cblas_sgemm(
            CblasRowMajor,
            CblasNoTrans,
            CblasTrans,
            static_cast<int>(T), static_cast<int>(2 * d_model_), static_cast<int>(d_model_),
            1.0F,
            conv_norm_.data(), static_cast<int>(d_model_),
            conv_pw1_weight, static_cast<int>(d_model_),
            0.0F,
            pw1_.data(), static_cast<int>(2 * d_model_));
        add(2);
        for (std::size_t t = 0; t < T; ++t) {
            const bool masked = conv_mask[t] != 0.0F;
            for (std::size_t d = 0; d < d_model_; ++d) {
                const float a = pw1_[t * 2 * d_model_ + d];
                const float b = pw1_[t * 2 * d_model_ + d_model_ + d];
                glu_[t * d_model_ + d] = masked ? 0.0F : a / (1.0F + std::exp(-b));
            }
        }
        add(3);
        const std::size_t cat_len = time_len + T;
        for (std::size_t d = 0; d < d_model_; ++d) {
            for (std::size_t k = 0; k < time_len; ++k) {
                conv_cat_[d * cat_len + k] = time_cache[d * time_len + k];
            }
            for (std::size_t t = 0; t < T; ++t) {
                conv_cat_[d * cat_len + time_len + t] = glu_[t * d_model_ + d];
            }
            for (std::size_t k = 0; k < time_len; ++k) {
                next_time[d * time_len + k] = conv_cat_[d * cat_len + (cat_len - time_len + k)];
            }
        }
        add(4);
        if (cat_len < conv_kernel_ + T - 1) {
            throw std::runtime_error("direct layer0 conv expects enough cached frames for valid depthwise conv");
        }
        for (std::size_t t = 0; t < T; ++t) {
            for (std::size_t d = 0; d < d_model_; ++d) {
                float sum = 0.0F;
                for (std::size_t k = 0; k < conv_kernel_; ++k) {
                    sum += conv_cat_[d * cat_len + t + k] * conv_dw_weight[d * conv_kernel_ + k];
                }
                dw_[t * d_model_ + d] = sum;
            }
        }
        add(5);
        apply_layer_norm_raw(dw_.data(), T, d_model_, weights_->conv_bn_weight_, weights_->conv_bn_bias_, epsilon_, bn_.data());
        for (std::size_t i = 0; i < T * d_model_; ++i) {
            const float v = bn_[i];
            conv_act_[i] = v / (1.0F + std::exp(-v));
        }
        add(6);
        cblas_sgemm(
            CblasRowMajor,
            CblasNoTrans,
            CblasTrans,
            static_cast<int>(T), static_cast<int>(d_model_), static_cast<int>(d_model_),
            1.0F,
            conv_act_.data(), static_cast<int>(d_model_),
            conv_pw2_weight, static_cast<int>(d_model_),
            0.0F,
            output, static_cast<int>(d_model_));
        add(7);
    }

    std::shared_ptr<const DirectLayerWeights> weights_;
    static constexpr std::size_t d_model_ = 1024;
    static constexpr std::size_t ff_hidden_ = 4096;
    static constexpr std::size_t heads_ = 8;
    static constexpr std::size_t head_dim_ = 128;
    static constexpr std::size_t conv_kernel_ = 9;
    static constexpr float epsilon_ = 1.0e-5F;
    mutable std::vector<float> norm_, hidden_, activated_, projected_, x1_, xnorm_, next_channel_, kv_, q_, k_, v_, pos_;
    mutable std::vector<float> scores_, probs_, context_, attn_out_, x2_, conv_norm_, pw1_, glu_, conv_cat_, next_time_, kv_fused_;
    mutable std::vector<float> dw_, bn_, conv_act_, conv_out_, x3_, x4_, output_;
    bool pos_projection_cache_enabled_ = false;
    mutable const float* cached_pos_ptr_ = nullptr;
    mutable std::size_t cached_pos_len_ = 0;
    bool projected_kv_cache_enabled_ = false;
    mutable bool projected_kv_cache_valid_ = false;
    mutable std::size_t projected_kv_cache_len_ = 0;
    mutable std::vector<float> projected_k_cache_, projected_v_cache_;

};

class DirectEncoderWeights {
  public:
    DirectEncoderWeights(
        std::string artifact_dir,
        std::string graph_label = "steady",
        std::size_t layer_count = 24,
        std::string weight_mode = "all_predequant")
        : DirectEncoderWeights(
              std::move(artifact_dir), std::move(graph_label), layer_count, parse_direct_weight_mode(weight_mode)) {}

    DirectEncoderWeights(
        std::string artifact_dir,
        std::string graph_label,
        std::size_t layer_count,
        DirectWeightMode weight_mode)
        : artifact_dir_(std::move(artifact_dir)),
          graph_label_(std::move(graph_label)),
          layer_count_(layer_count),
          weight_mode_(weight_mode) {
        if (layer_count_ == 0 || layer_count_ > 24) {
            throw std::runtime_error("DirectEncoderWeights layer_count must be in 1..24");
        }
        layers_.reserve(layer_count_);
        for (std::size_t layer = 0; layer < layer_count_; ++layer) {
            layers_.push_back(std::make_shared<DirectLayerWeights>(artifact_dir_, graph_label_, weight_mode_, layer));
        }
    }

    py::dict info() const {
        py::dict result;
        result["graph_label"] = graph_label_;
        result["layer_count"] = layer_count_;
        result["weight_mode"] = direct_weight_mode_label(weight_mode_);
        result["precompute_linears"] = weight_mode_ != DirectWeightMode::AllPacked;
        result["shared_immutable_weights"] = true;
        result["per_stream_state_included"] = false;
        result["linears_per_layer"] = 9;
        result["storage_bytes"] = storage_bytes_info();
        return result;
    }

    py::dict storage_bytes_info() const {
        constexpr std::array<const char*, 20> keys = {
            "retained_packed_q4_bytes",
            "fp32_predequant_bytes",
            "feed_forward_linear1_s4_u8_bytes",
            "feed_forward_linear1_fp32_bytes",
            "feed_forward_linear2_fp32_bytes",
            "feed_forward_linear2_q4_fused_bytes",
            "attention_fp32_predequant_bytes",
            "attention_q_fp32_bytes",
            "attention_k_fp32_bytes",
            "attention_v_fp32_bytes",
            "attention_out_fp32_bytes",
            "attention_q4_fused_bytes",
            "attention_kv_fused_fp32_bytes",
            "pos_fp32_predequant_bytes",
            "conv_weight_bytes",
            "conv_weight_fp32_bytes",
            "conv_weight_fp16_bytes",
            "aux_weight_bytes",
            "projected_pos_cache_bytes",
            "total_weight_bytes",
        };
        std::unordered_map<std::string, std::size_t> totals;
        for (const char* key : keys) {
            totals.emplace(key, 0);
        }
        for (const auto& layer : layers_) {
            const py::dict layer_info = layer->storage_bytes_info();
            for (const char* key : keys) {
                totals[key] += py::cast<std::size_t>(layer_info[key]);
            }
        }
        py::dict result;
        for (const char* key : keys) {
            result[key] = totals[key];
        }
        result["total_weight_mib"] = static_cast<double>(totals["total_weight_bytes"]) / (1024.0 * 1024.0);
        return result;
    }

    std::shared_ptr<const DirectLayerWeights> layer(std::size_t index) const {
        if (index >= layers_.size()) {
            throw std::runtime_error("DirectEncoderWeights layer index out of range");
        }
        return layers_[index];
    }

    const std::string& graph_label() const { return graph_label_; }
    std::size_t layer_count() const { return layer_count_; }
    DirectWeightMode weight_mode() const { return weight_mode_; }

  private:
    std::string artifact_dir_;
    std::string graph_label_;
    std::size_t layer_count_ = 0;
    DirectWeightMode weight_mode_ = DirectWeightMode::AllPredequantized;
    std::vector<std::shared_ptr<const DirectLayerWeights>> layers_;
};

struct DirectLiveEncoderProfile {
    std::array<double, 14> layer_phases_ms{};
    std::array<double, 8> conv_phases_ms{};
    double preencoder_ms = 0.0;
    double stack_total_ms = 0.0;
    double final_transpose_ms = 0.0;
    double chunk_copy_ms = 0.0;
};

class DirectSteadyStackExperiment {
  public:
    DirectSteadyStackExperiment(
        std::string artifact_dir,
        std::string graph_label = "steady",
        std::size_t layer_count = 24,
        bool precompute_linears = true)
        : DirectSteadyStackExperiment(
              std::move(artifact_dir),
              std::move(graph_label),
              layer_count,
              precompute_linears ? DirectWeightMode::AllPredequantized : DirectWeightMode::AllPacked) {}

    DirectSteadyStackExperiment(
        std::string artifact_dir,
        std::string graph_label,
        std::size_t layer_count,
        std::string weight_mode)
        : DirectSteadyStackExperiment(
              std::move(artifact_dir), std::move(graph_label), layer_count, parse_direct_weight_mode(weight_mode)) {}

    DirectSteadyStackExperiment(
        std::string artifact_dir,
        std::string graph_label,
        std::size_t layer_count,
        DirectWeightMode weight_mode)
        : DirectSteadyStackExperiment(std::make_shared<DirectEncoderWeights>(
              std::move(artifact_dir), std::move(graph_label), layer_count, weight_mode)) {}

    explicit DirectSteadyStackExperiment(std::shared_ptr<const DirectEncoderWeights> weights)
        : weights_(std::move(weights)) {
        if (!weights_) {
            throw std::runtime_error("DirectSteadyStackExperiment requires non-null shared weights");
        }
        layer_count_ = weights_->layer_count();
        precompute_linears_ = weights_->weight_mode() != DirectWeightMode::AllPacked;
        layers_.reserve(layer_count_);
        for (std::size_t layer = 0; layer < layer_count_; ++layer) {
            auto direct_layer = std::make_unique<DirectLayer0Experiment>(weights_->layer(layer));
            direct_layer->set_pos_projection_cache_enabled(true);
            layers_.push_back(std::move(direct_layer));
        }
    }

    py::dict info() const {
        py::dict result;
        result["graph_label"] = weights_->graph_label();
        result["layer_count"] = layer_count_;
        result["precompute_linears"] = precompute_linears_;
        result["weight_mode"] = direct_weight_mode_label(weights_->weight_mode());
        result["shared_immutable_weights"] = true;
        result["uses_interpreter"] = false;
        result["projected_kv_cache_enabled"] = projected_kv_cache_enabled_;
        result["scope"] = "direct fixed-schedule steady layer stack benchmark";
        return result;
    }

    void set_projected_kv_cache_enabled(bool enabled) {
        projected_kv_cache_enabled_ = enabled;
        for (const auto& layer : layers_) {
            layer->set_projected_kv_cache_enabled(enabled);
        }
    }

    void reset_projected_kv_caches() const {
        for (const auto& layer : layers_) {
            layer->reset_projected_kv_cache();
        }
    }

    void run_raw_full(
        const float* x_ptr,
        const float* pos_ptr,
        const float* channel_cache_ptr,
        const float* time_cache_ptr,
        const float* attn_mask_ptr,
        const float* conv_mask_ptr,
        std::size_t T,
        std::size_t pos_len,
        std::size_t channel_len,
        std::size_t time_len,
        float* output_ptr,
        float* next_channel_cache_ptr,
        float* next_time_cache_ptr,
        std::array<double, 14>* layer_phases_ms = nullptr,
        std::array<double, 8>* conv_phases_ms = nullptr) const {
        const std::size_t TD = T * d_model_;
        const std::size_t channel_size = channel_len * d_model_;
        const std::size_t time_size = time_len * d_model_;
        current_.assign(x_ptr, x_ptr + TD);
        next_.resize(TD);
        next_channel_.resize(channel_size);
        next_time_.resize(time_size);
        for (std::size_t layer = 0; layer < layer_count_; ++layer) {
            const float* channel = channel_cache_ptr + layer * channel_size;
            const float* time = time_cache_ptr + layer * time_size;
            float* next_channel = next_channel_cache_ptr + layer * channel_size;
            float* next_time = next_time_cache_ptr + layer * time_size;
            layers_[layer]->run_raw(
                current_.data(), pos_ptr, channel, time, attn_mask_ptr, conv_mask_ptr, T, pos_len, channel_len,
                time_len, next_.data(), next_channel_.data(), next_time_.data(), layer_phases_ms, conv_phases_ms);
            const auto cache_copy_start = std::chrono::steady_clock::now();
            std::copy(next_channel_.begin(), next_channel_.end(), next_channel);
            std::copy(next_time_.begin(), next_time_.end(), next_time);
            if (layer_phases_ms != nullptr) {
                const auto cache_copy_end = std::chrono::steady_clock::now();
                (*layer_phases_ms)[13] += std::chrono::duration<double, std::milli>(cache_copy_end - cache_copy_start).count();
            }
            current_.swap(next_);
        }
        std::copy(current_.begin(), current_.end(), output_ptr);
    }

    py::dict benchmark(
        py::array_t<float, py::array::c_style | py::array::forcecast> x,
        py::array_t<float, py::array::c_style | py::array::forcecast> pos_enc,
        py::array_t<float, py::array::c_style | py::array::forcecast> channel_cache,
        py::array_t<float, py::array::c_style | py::array::forcecast> time_cache,
        py::array_t<float, py::array::c_style | py::array::forcecast> attn_mask,
        py::array_t<float, py::array::c_style | py::array::forcecast> conv_mask,
        int iterations = 10,
        int warmup = 2) const {
        if (iterations <= 0 || warmup < 0) {
            throw std::runtime_error("benchmark iterations must be > 0 and warmup must be >= 0");
        }
        const auto x_info = x.request();
        const auto pos_info = pos_enc.request();
        const auto channel_info = channel_cache.request();
        const auto time_info = time_cache.request();
        const auto attn_info = attn_mask.request();
        const auto conv_info = conv_mask.request();
        if (x_info.ndim != 3 || static_cast<std::size_t>(x_info.shape[0]) != 1
            || static_cast<std::size_t>(x_info.shape[2]) != d_model_) {
            throw std::runtime_error("x must be shaped [1, T, 1024]");
        }
        if (pos_info.ndim != 3 || static_cast<std::size_t>(pos_info.shape[0]) != 1
            || static_cast<std::size_t>(pos_info.shape[2]) != d_model_) {
            throw std::runtime_error("pos_enc must be shaped [1, L, 1024]");
        }
        if (channel_info.ndim != 3 || static_cast<std::size_t>(channel_info.shape[0]) != 1
            || static_cast<std::size_t>(channel_info.shape[2]) != d_model_) {
            throw std::runtime_error("channel_cache must be shaped [1, C, 1024]");
        }
        if (time_info.ndim != 3 || static_cast<std::size_t>(time_info.shape[0]) != 1
            || static_cast<std::size_t>(time_info.shape[1]) != d_model_) {
            throw std::runtime_error("time_cache must be shaped [1, 1024, K]");
        }
        const std::size_t T = static_cast<std::size_t>(x_info.shape[1]);
        const std::size_t pos_len = static_cast<std::size_t>(pos_info.shape[1]);
        const std::size_t channel_len = static_cast<std::size_t>(channel_info.shape[1]);
        const std::size_t time_len = static_cast<std::size_t>(time_info.shape[2]);
        const std::size_t S = channel_len + T;
        if (attn_info.ndim != 3 || static_cast<std::size_t>(attn_info.shape[0]) != 1
            || static_cast<std::size_t>(attn_info.shape[1]) != T || static_cast<std::size_t>(attn_info.shape[2]) != S) {
            throw std::runtime_error("attn_mask must be shaped [1, T, channel_len + T]");
        }
        if (conv_info.ndim != 2 || static_cast<std::size_t>(conv_info.shape[0]) != 1
            || static_cast<std::size_t>(conv_info.shape[1]) != T) {
            throw std::runtime_error("conv_mask must be shaped [1, T]");
        }

        const auto* x_ptr = static_cast<const float*>(x_info.ptr);
        const auto* pos_ptr = static_cast<const float*>(pos_info.ptr);
        const auto* channel_ptr = static_cast<const float*>(channel_info.ptr);
        const auto* time_ptr = static_cast<const float*>(time_info.ptr);
        const auto* attn_mask_ptr = static_cast<const float*>(attn_info.ptr);
        const auto* conv_mask_ptr = static_cast<const float*>(conv_info.ptr);
        const std::size_t TD = T * d_model_;
        const std::size_t channel_size = channel_len * d_model_;
        const std::size_t time_size = time_len * d_model_;

        current_.assign(x_ptr, x_ptr + TD);
        next_.resize(TD);
        channel_caches_.resize(layer_count_ * channel_size);
        next_channel_.resize(channel_size);
        time_caches_.resize(layer_count_ * time_size);
        next_time_.resize(time_size);
        for (std::size_t layer = 0; layer < layer_count_; ++layer) {
            std::copy(channel_ptr, channel_ptr + channel_size, channel_caches_.data() + layer * channel_size);
            std::copy(time_ptr, time_ptr + time_size, time_caches_.data() + layer * time_size);
        }

        auto compute_once = [&]() {
            std::copy(x_ptr, x_ptr + TD, current_.data());
            for (std::size_t layer = 0; layer < layer_count_; ++layer) {
                float* channel = channel_caches_.data() + layer * channel_size;
                float* time = time_caches_.data() + layer * time_size;
                layers_[layer]->run_raw(
                    current_.data(), pos_ptr, channel, time, attn_mask_ptr, conv_mask_ptr, T, pos_len, channel_len,
                    time_len, next_.data(), next_channel_.data(), next_time_.data());
                std::copy(next_channel_.begin(), next_channel_.end(), channel);
                std::copy(next_time_.begin(), next_time_.end(), time);
                current_.swap(next_);
            }
        };

        for (int i = 0; i < warmup; ++i) {
            compute_once();
        }
        std::vector<double> samples_ms;
        samples_ms.reserve(static_cast<std::size_t>(iterations));
        double total_ms = 0.0;
        double min_ms = std::numeric_limits<double>::infinity();
        double max_ms = 0.0;
        for (int i = 0; i < iterations; ++i) {
            const auto start = std::chrono::steady_clock::now();
            compute_once();
            const auto end = std::chrono::steady_clock::now();
            const double elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();
            samples_ms.push_back(elapsed_ms);
            total_ms += elapsed_ms;
            min_ms = std::min(min_ms, elapsed_ms);
            max_ms = std::max(max_ms, elapsed_ms);
        }
        py::dict result;
        result["iterations"] = iterations;
        result["warmup"] = warmup;
        result["layer_count"] = layer_count_;
        result["mean_ms"] = total_ms / static_cast<double>(iterations);
        result["min_ms"] = min_ms;
        result["max_ms"] = max_ms;
        result["samples_ms"] = samples_ms;
        result["mean_ms_per_layer"] = total_ms / static_cast<double>(iterations) / static_cast<double>(layer_count_);
        result["precompute_linears"] = precompute_linears_;
        result["weight_mode"] = direct_weight_mode_label(weights_->weight_mode());
        result["shared_immutable_weights"] = true;
        result["blas_backend"] = NEMOTRON_INT4_BLAS_BACKEND;
        return result;
    }

  private:
    std::shared_ptr<const DirectEncoderWeights> weights_;
    std::size_t layer_count_ = 0;
    bool precompute_linears_ = true;
    bool projected_kv_cache_enabled_ = false;
    static constexpr std::size_t d_model_ = 1024;
    std::vector<std::unique_ptr<DirectLayer0Experiment>> layers_;
    mutable std::vector<float> current_;
    mutable std::vector<float> next_;
    mutable std::vector<float> channel_caches_;
    mutable std::vector<float> next_channel_;
    mutable std::vector<float> time_caches_;
    mutable std::vector<float> next_time_;
};


class DirectSteadyChunkExperiment {
  public:
    DirectSteadyChunkExperiment(
        std::string artifact_dir,
        std::string graph_label = "steady",
        std::string weight_mode = "ffn_predequant")
        : DirectSteadyChunkExperiment(
              artifact_dir,
              graph_label,
              std::make_shared<DirectEncoderWeights>(artifact_dir, graph_label, 24, weight_mode)) {}

    DirectSteadyChunkExperiment(
        std::string artifact_dir,
        std::string graph_label,
        std::shared_ptr<DirectEncoderWeights> weights)
        : artifact_dir_(std::move(artifact_dir)),
          graph_label_(std::move(graph_label)),
          preencoder_(artifact_dir_, graph_label_, true),
          weights_(std::move(weights)),
          stack_(weights_) {
        if (!weights_) {
            throw std::runtime_error("DirectSteadyChunkExperiment requires non-null shared weights");
        }
        load_fixed_auxiliary_tensors();
    }

    py::dict info() const {
        py::dict result;
        result["graph_label"] = graph_label_;
        result["weight_mode"] = direct_weight_mode_label(weights_->weight_mode());
        result["input_contract"] = "steady audio_signal,length,cache_last_channel,cache_last_time,cache_last_channel_len";
        result["fixed_audio_shape"] = std::vector<std::size_t>{1, 128, 41};
        result["output_shape"] = std::vector<std::size_t>{1, 1024, 4};
        result["encoded_lengths_shape"] = std::vector<std::size_t>{1};
        result["channel_cache_shape"] = std::vector<std::size_t>{1, 24, 56, 1024};
        result["time_cache_shape"] = std::vector<std::size_t>{1, 24, 1024, 8};
        result["uses_interpreter_in_timed_path"] = false;
        result["fixed_aux_loaded_from_graph_plan"] = true;
        result["projected_kv_cache_enabled"] = stack_.info()["projected_kv_cache_enabled"];
        return result;
    }

    void set_projected_kv_cache_enabled(bool enabled) {
        stack_.set_projected_kv_cache_enabled(enabled);
    }

    void reset_projected_kv_caches() const {
        stack_.reset_projected_kv_caches();
    }

    py::dict run(
        py::array_t<float, py::array::c_style | py::array::forcecast> audio_signal,
        py::array_t<std::int64_t, py::array::c_style | py::array::forcecast> length,
        py::array_t<float, py::array::c_style | py::array::forcecast> cache_last_channel,
        py::array_t<float, py::array::c_style | py::array::forcecast> cache_last_time,
        py::array_t<std::int64_t, py::array::c_style | py::array::forcecast> cache_last_channel_len) const {
        const auto audio_info = audio_signal.request();
        const auto length_info = length.request();
        const auto channel_info = cache_last_channel.request();
        const auto time_info = cache_last_time.request();
        const auto channel_len_info = cache_last_channel_len.request();
        validate_inputs(audio_info, length_info, channel_info, time_info, channel_len_info);
        run_once(static_cast<const float*>(audio_info.ptr), static_cast<const float*>(channel_info.ptr), static_cast<const float*>(time_info.ptr));
        return make_result_dict();
    }

    void run_raw_into(
        const float* audio,
        const float* channel,
        const float* time,
        float* output,
        float* next_channel,
        float* next_time,
        DirectLiveEncoderProfile* profile = nullptr) const {
        run_once(audio, channel, time, profile);
        const auto copy_start = std::chrono::steady_clock::now();
        std::copy(outputs_.begin(), outputs_.end(), output);
        std::copy(next_channel_.begin(), next_channel_.end(), next_channel);
        std::copy(next_time_.begin(), next_time_.end(), next_time);
        if (profile != nullptr) {
            const auto copy_end = std::chrono::steady_clock::now();
            profile->chunk_copy_ms += std::chrono::duration<double, std::milli>(copy_end - copy_start).count();
        }
    }

    py::dict benchmark(
        py::array_t<float, py::array::c_style | py::array::forcecast> audio_signal,
        py::array_t<std::int64_t, py::array::c_style | py::array::forcecast> length,
        py::array_t<float, py::array::c_style | py::array::forcecast> cache_last_channel,
        py::array_t<float, py::array::c_style | py::array::forcecast> cache_last_time,
        py::array_t<std::int64_t, py::array::c_style | py::array::forcecast> cache_last_channel_len,
        int iterations = 3,
        int warmup = 1) const {
        if (iterations <= 0 || warmup < 0) {
            throw std::runtime_error("benchmark iterations must be > 0 and warmup must be >= 0");
        }
        const auto audio_info = audio_signal.request();
        const auto length_info = length.request();
        const auto channel_info = cache_last_channel.request();
        const auto time_info = cache_last_time.request();
        const auto channel_len_info = cache_last_channel_len.request();
        validate_inputs(audio_info, length_info, channel_info, time_info, channel_len_info);
        const auto* audio = static_cast<const float*>(audio_info.ptr);
        const auto* channel = static_cast<const float*>(channel_info.ptr);
        const auto* time = static_cast<const float*>(time_info.ptr);
        for (int i = 0; i < warmup; ++i) {
            run_once(audio, channel, time);
        }
        std::vector<double> samples_ms;
        samples_ms.reserve(static_cast<std::size_t>(iterations));
        double total_ms = 0.0;
        double min_ms = std::numeric_limits<double>::infinity();
        double max_ms = 0.0;
        for (int i = 0; i < iterations; ++i) {
            const auto start = std::chrono::steady_clock::now();
            run_once(audio, channel, time);
            const auto end = std::chrono::steady_clock::now();
            const double elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();
            samples_ms.push_back(elapsed_ms);
            total_ms += elapsed_ms;
            min_ms = std::min(min_ms, elapsed_ms);
            max_ms = std::max(max_ms, elapsed_ms);
        }
        py::dict result;
        result["iterations"] = iterations;
        result["warmup"] = warmup;
        result["mean_ms"] = total_ms / static_cast<double>(iterations);
        result["min_ms"] = min_ms;
        result["max_ms"] = max_ms;
        result["samples_ms"] = samples_ms;
        result["weight_mode"] = direct_weight_mode_label(weights_->weight_mode());
        result["blas_backend"] = NEMOTRON_INT4_BLAS_BACKEND;
        result["uses_interpreter_in_timed_path"] = false;
        result["preencoder_scratch_float_count"] = 1144576;
        return result;
    }

  private:
    void validate_inputs(
        const py::buffer_info& audio,
        const py::buffer_info& length,
        const py::buffer_info& channel,
        const py::buffer_info& time,
        const py::buffer_info& channel_len) const {
        if (audio.ndim != 3 || static_cast<std::size_t>(audio.shape[0]) != 1 || static_cast<std::size_t>(audio.shape[1]) != 128
            || static_cast<std::size_t>(audio.shape[2]) != 41) {
            throw std::runtime_error("audio_signal must be [1,128,41]");
        }
        if (length.ndim != 1 || static_cast<std::size_t>(length.shape[0]) != 1) {
            throw std::runtime_error("length must be [1]");
        }
        if (channel.ndim != 4 || static_cast<std::size_t>(channel.shape[0]) != 1 || static_cast<std::size_t>(channel.shape[1]) != 24
            || static_cast<std::size_t>(channel.shape[2]) != 56 || static_cast<std::size_t>(channel.shape[3]) != 1024) {
            throw std::runtime_error("cache_last_channel must be [1,24,56,1024]");
        }
        if (time.ndim != 4 || static_cast<std::size_t>(time.shape[0]) != 1 || static_cast<std::size_t>(time.shape[1]) != 24
            || static_cast<std::size_t>(time.shape[2]) != 1024 || static_cast<std::size_t>(time.shape[3]) != 8) {
            throw std::runtime_error("cache_last_time must be [1,24,1024,8]");
        }
        if (channel_len.ndim != 1 || static_cast<std::size_t>(channel_len.shape[0]) != 1) {
            throw std::runtime_error("cache_last_channel_len must be [1]");
        }
    }

    py::array_t<float> vector_to_array(const std::vector<float>& values, const std::vector<std::size_t>& shape) const {
        std::vector<py::ssize_t> py_shape;
        py_shape.reserve(shape.size());
        for (const auto dim : shape) py_shape.push_back(static_cast<py::ssize_t>(dim));
        py::array_t<float> out(py_shape);
        const auto info = out.request();
        std::copy(values.begin(), values.end(), static_cast<float*>(info.ptr));
        return out;
    }

    py::array_t<std::int64_t> int64_vector_to_array(const std::vector<std::int64_t>& values, const std::vector<std::size_t>& shape) const {
        std::vector<py::ssize_t> py_shape;
        py_shape.reserve(shape.size());
        for (const auto dim : shape) py_shape.push_back(static_cast<py::ssize_t>(dim));
        py::array_t<std::int64_t> out(py_shape);
        const auto info = out.request();
        std::copy(values.begin(), values.end(), static_cast<std::int64_t*>(info.ptr));
        return out;
    }

    void load_fixed_auxiliary_tensors() {
        std::unordered_map<std::string, PlanTensor> inputs;
        PlanTensor audio;
        audio.set_shape({1, 128, 41});
        audio.values.assign(1 * 128 * 41, 0.0F);
        inputs.emplace("audio_signal", std::move(audio));
        PlanTensor length;
        length.set_shape({1});
        length.values = {41.0F};
        inputs.emplace("length", std::move(length));
        PlanTensor channel;
        channel.set_shape({1, 24, 56, 1024});
        channel.values.assign(1 * 24 * 56 * 1024, 0.0F);
        inputs.emplace("cache_last_channel", std::move(channel));
        PlanTensor time;
        time.set_shape({1, 24, 1024, 8});
        time.values.assign(1 * 24 * 1024 * 8, 0.0F);
        inputs.emplace("cache_last_time", std::move(time));
        PlanTensor channel_len;
        channel_len.set_shape({1});
        channel_len.values = {56.0F};
        inputs.emplace("cache_last_channel_len", std::move(channel_len));
        const std::string manifest = read_text_file(fs::path(artifact_dir_) / "manifest.json");
        const auto graph = find_graph_object(manifest, graph_label_);
        const auto values = execute_plan_values(
            fs::path(artifact_dir_), graph, graph_label_, std::move(inputs),
            {"/pos_enc/Slice_output_0", "/Slice_4_output_0", "/Slice_3_output_0"}, -1, nullptr);
        pos_enc_ = values.at("/pos_enc/Slice_output_0").values;
        attn_mask_ = values.at("/Slice_4_output_0").values;
        conv_mask_ = values.at("/Slice_3_output_0").values;
        if (pos_enc_.size() != 119 * 1024 || attn_mask_.size() != 4 * 60 || conv_mask_.size() != 4) {
            throw std::runtime_error("fixed steady auxiliary tensor shape mismatch");
        }
        audio_buffer_.assign(1 * 128 * 41, 0.0F);
    }

    void run_once(const float* audio, const float* channel, const float* time, DirectLiveEncoderProfile* profile = nullptr) const {
        preencoder_output_.resize(4 * 1024);
        stack_output_.resize(4 * 1024);
        next_channel_.resize(24 * 56 * 1024);
        next_time_.resize(24 * 1024 * 8);
        outputs_.resize(1024 * 4);
        auto mark = std::chrono::steady_clock::now();
        preencoder_.run_raw(audio, preencoder_output_.data());
        if (profile != nullptr) {
            const auto now = std::chrono::steady_clock::now();
            profile->preencoder_ms += std::chrono::duration<double, std::milli>(now - mark).count();
            mark = now;
        }
        stack_.run_raw_full(
            preencoder_output_.data(), pos_enc_.data(), channel, time, attn_mask_.data(), conv_mask_.data(), 4, 119, 56, 8,
            stack_output_.data(), next_channel_.data(), next_time_.data(), profile == nullptr ? nullptr : &profile->layer_phases_ms,
            profile == nullptr ? nullptr : &profile->conv_phases_ms);
        if (profile != nullptr) {
            const auto now = std::chrono::steady_clock::now();
            profile->stack_total_ms += std::chrono::duration<double, std::milli>(now - mark).count();
            mark = now;
        }
        for (std::size_t t = 0; t < 4; ++t) {
            for (std::size_t d = 0; d < 1024; ++d) {
                outputs_[d * 4 + t] = stack_output_[t * 1024 + d];
            }
        }
        if (profile != nullptr) {
            const auto now = std::chrono::steady_clock::now();
            profile->final_transpose_ms += std::chrono::duration<double, std::milli>(now - mark).count();
        }
    }

    py::dict make_result_dict() const {
        py::dict result;
        result["outputs"] = vector_to_array(outputs_, {1, 1024, 4});
        result["encoded_lengths"] = int64_vector_to_array({4}, {1});
        result["cache_last_channel_next"] = vector_to_array(next_channel_, {1, 24, 56, 1024});
        result["cache_last_time_next"] = vector_to_array(next_time_, {1, 24, 1024, 8});
        result["cache_last_channel_next_len"] = int64_vector_to_array({56}, {1});
        return result;
    }

    std::string artifact_dir_;
    std::string graph_label_;
    mutable DirectPreencoderExperiment preencoder_;
    std::shared_ptr<DirectEncoderWeights> weights_;
    mutable DirectSteadyStackExperiment stack_;
    std::vector<float> pos_enc_, attn_mask_, conv_mask_;
    mutable std::vector<float> audio_buffer_, preencoder_output_, stack_output_, outputs_, next_channel_, next_time_;
};


class DirectStep0ChunkExperiment {
  public:
    DirectStep0ChunkExperiment(
        std::string artifact_dir,
        std::string graph_label = "step0",
        std::string weight_mode = "ffn_predequant")
        : DirectStep0ChunkExperiment(
              artifact_dir,
              graph_label,
              std::make_shared<DirectEncoderWeights>(artifact_dir, graph_label, 24, weight_mode)) {}

    DirectStep0ChunkExperiment(
        std::string artifact_dir,
        std::string graph_label,
        std::shared_ptr<DirectEncoderWeights> weights)
        : artifact_dir_(std::move(artifact_dir)),
          graph_label_(std::move(graph_label)),
          preencoder_(artifact_dir_, graph_label_, true),
          weights_(std::move(weights)),
          stack_(weights_) {
        if (!weights_) {
            throw std::runtime_error("DirectStep0ChunkExperiment requires non-null shared weights");
        }
        load_fixed_auxiliary_tensors();
    }

    py::dict info() const {
        py::dict result;
        result["graph_label"] = graph_label_;
        result["weight_mode"] = direct_weight_mode_label(weights_->weight_mode());
        result["input_contract"] = "step0 audio_signal,length,empty cache_last_channel,empty cache_last_time,cache_last_channel_len=0";
        result["fixed_audio_shape"] = std::vector<std::size_t>{1, 128, 33};
        result["preencoder_frames"] = 5;
        result["output_shape"] = std::vector<std::size_t>{1, 1024, 4};
        result["explicit_time_cache_left_padding"] = 8;
        result["uses_interpreter_in_timed_path"] = false;
        result["fixed_aux_loaded_from_graph_plan"] = true;
        result["projected_kv_cache_enabled"] = stack_.info()["projected_kv_cache_enabled"];
        return result;
    }

    void set_projected_kv_cache_enabled(bool enabled) {
        stack_.set_projected_kv_cache_enabled(enabled);
    }

    void reset_projected_kv_caches() const {
        stack_.reset_projected_kv_caches();
    }

    py::dict run(
        py::array_t<float, py::array::c_style | py::array::forcecast> audio_signal,
        py::array_t<std::int64_t, py::array::c_style | py::array::forcecast> length,
        py::array_t<float, py::array::c_style | py::array::forcecast> cache_last_channel,
        py::array_t<float, py::array::c_style | py::array::forcecast> cache_last_time,
        py::array_t<std::int64_t, py::array::c_style | py::array::forcecast> cache_last_channel_len) const {
        const auto audio_info = audio_signal.request();
        const auto length_info = length.request();
        const auto channel_info = cache_last_channel.request();
        const auto time_info = cache_last_time.request();
        const auto channel_len_info = cache_last_channel_len.request();
        validate_inputs(audio_info, length_info, channel_info, time_info, channel_len_info);
        run_once(static_cast<const float*>(audio_info.ptr), static_cast<const float*>(channel_info.ptr), static_cast<const float*>(time_info.ptr));
        return make_result_dict();
    }

    void run_raw_into(
        const float* audio,
        const float* channel,
        const float* time,
        float* output,
        float* next_channel,
        float* next_time,
        DirectLiveEncoderProfile* profile = nullptr) const {
        run_once(audio, channel, time, profile);
        const auto copy_start = std::chrono::steady_clock::now();
        std::copy(outputs_.begin(), outputs_.end(), output);
        std::copy(next_channel_.begin(), next_channel_.end(), next_channel);
        std::copy(next_time_.begin(), next_time_.end(), next_time);
        if (profile != nullptr) {
            const auto copy_end = std::chrono::steady_clock::now();
            profile->chunk_copy_ms += std::chrono::duration<double, std::milli>(copy_end - copy_start).count();
        }
    }

    py::dict benchmark(
        py::array_t<float, py::array::c_style | py::array::forcecast> audio_signal,
        py::array_t<std::int64_t, py::array::c_style | py::array::forcecast> length,
        py::array_t<float, py::array::c_style | py::array::forcecast> cache_last_channel,
        py::array_t<float, py::array::c_style | py::array::forcecast> cache_last_time,
        py::array_t<std::int64_t, py::array::c_style | py::array::forcecast> cache_last_channel_len,
        int iterations = 3,
        int warmup = 1) const {
        if (iterations <= 0 || warmup < 0) {
            throw std::runtime_error("benchmark iterations must be > 0 and warmup must be >= 0");
        }
        const auto audio_info = audio_signal.request();
        const auto length_info = length.request();
        const auto channel_info = cache_last_channel.request();
        const auto time_info = cache_last_time.request();
        const auto channel_len_info = cache_last_channel_len.request();
        validate_inputs(audio_info, length_info, channel_info, time_info, channel_len_info);
        const auto* audio = static_cast<const float*>(audio_info.ptr);
        const auto* channel = static_cast<const float*>(channel_info.ptr);
        const auto* time = static_cast<const float*>(time_info.ptr);
        for (int i = 0; i < warmup; ++i) run_once(audio, channel, time);
        std::vector<double> samples_ms;
        samples_ms.reserve(static_cast<std::size_t>(iterations));
        double total_ms = 0.0;
        double min_ms = std::numeric_limits<double>::infinity();
        double max_ms = 0.0;
        for (int i = 0; i < iterations; ++i) {
            const auto start = std::chrono::steady_clock::now();
            run_once(audio, channel, time);
            const auto end = std::chrono::steady_clock::now();
            const double elapsed_ms = std::chrono::duration<double, std::milli>(end - start).count();
            samples_ms.push_back(elapsed_ms);
            total_ms += elapsed_ms;
            min_ms = std::min(min_ms, elapsed_ms);
            max_ms = std::max(max_ms, elapsed_ms);
        }
        py::dict result;
        result["iterations"] = iterations;
        result["warmup"] = warmup;
        result["mean_ms"] = total_ms / static_cast<double>(iterations);
        result["min_ms"] = min_ms;
        result["max_ms"] = max_ms;
        result["samples_ms"] = samples_ms;
        result["weight_mode"] = direct_weight_mode_label(weights_->weight_mode());
        result["blas_backend"] = NEMOTRON_INT4_BLAS_BACKEND;
        result["uses_interpreter_in_timed_path"] = false;
        result["explicit_time_cache_left_padding"] = 8;
        return result;
    }

  private:
    void validate_inputs(
        const py::buffer_info& audio,
        const py::buffer_info& length,
        const py::buffer_info& channel,
        const py::buffer_info& time,
        const py::buffer_info& channel_len) const {
        if (audio.ndim != 3 || static_cast<std::size_t>(audio.shape[0]) != 1 || static_cast<std::size_t>(audio.shape[1]) != 128
            || static_cast<std::size_t>(audio.shape[2]) != 33) {
            throw std::runtime_error("step0 audio_signal must be [1,128,33]");
        }
        if (length.ndim != 1 || static_cast<std::size_t>(length.shape[0]) != 1) throw std::runtime_error("length must be [1]");
        if (channel.ndim != 4 || static_cast<std::size_t>(channel.shape[0]) != 1 || static_cast<std::size_t>(channel.shape[1]) != 24
            || static_cast<std::size_t>(channel.shape[2]) != 56 || static_cast<std::size_t>(channel.shape[3]) != 1024) {
            throw std::runtime_error("cache_last_channel must be [1,24,56,1024]");
        }
        if (time.ndim != 4 || static_cast<std::size_t>(time.shape[0]) != 1 || static_cast<std::size_t>(time.shape[1]) != 24
            || static_cast<std::size_t>(time.shape[2]) != 1024 || static_cast<std::size_t>(time.shape[3]) != 8) {
            throw std::runtime_error("cache_last_time must be [1,24,1024,8]");
        }
        if (channel_len.ndim != 1 || static_cast<std::size_t>(channel_len.shape[0]) != 1) {
            throw std::runtime_error("cache_last_channel_len must be [1]");
        }
    }

    py::array_t<float> vector_to_array(const std::vector<float>& values, const std::vector<std::size_t>& shape) const {
        std::vector<py::ssize_t> py_shape;
        for (const auto dim : shape) py_shape.push_back(static_cast<py::ssize_t>(dim));
        py::array_t<float> out(py_shape);
        const auto info = out.request();
        std::copy(values.begin(), values.end(), static_cast<float*>(info.ptr));
        return out;
    }

    py::array_t<std::int64_t> int64_vector_to_array(const std::vector<std::int64_t>& values, const std::vector<std::size_t>& shape) const {
        std::vector<py::ssize_t> py_shape;
        for (const auto dim : shape) py_shape.push_back(static_cast<py::ssize_t>(dim));
        py::array_t<std::int64_t> out(py_shape);
        const auto info = out.request();
        std::copy(values.begin(), values.end(), static_cast<std::int64_t*>(info.ptr));
        return out;
    }

    void load_fixed_auxiliary_tensors() {
        std::unordered_map<std::string, PlanTensor> inputs;
        PlanTensor audio;
        audio.set_shape({1, 128, 33});
        audio.values.assign(1 * 128 * 33, 0.0F);
        inputs.emplace("audio_signal", std::move(audio));
        PlanTensor length;
        length.set_shape({1});
        length.values = {33.0F};
        inputs.emplace("length", std::move(length));
        PlanTensor channel;
        channel.set_shape({1, 24, 56, 1024});
        channel.values.assign(1 * 24 * 56 * 1024, 0.0F);
        inputs.emplace("cache_last_channel", std::move(channel));
        PlanTensor time;
        time.set_shape({1, 24, 1024, 8});
        time.values.assign(1 * 24 * 1024 * 8, 0.0F);
        inputs.emplace("cache_last_time", std::move(time));
        PlanTensor channel_len;
        channel_len.set_shape({1});
        channel_len.values = {0.0F};
        inputs.emplace("cache_last_channel_len", std::move(channel_len));
        const std::string manifest = read_text_file(fs::path(artifact_dir_) / "manifest.json");
        const auto graph = find_graph_object(manifest, graph_label_);
        const auto values = execute_plan_values(
            fs::path(artifact_dir_), graph, graph_label_, std::move(inputs),
            {"/pos_enc/Slice_output_0", "/Slice_3_output_0", "/Slice_2_output_0"}, -1, nullptr);
        pos_enc_ = values.at("/pos_enc/Slice_output_0").values;
        attn_mask_ = values.at("/Slice_3_output_0").values;
        conv_mask_ = values.at("/Slice_2_output_0").values;
        if (pos_enc_.size() != 121 * 1024 || attn_mask_.size() != 5 * 61 || conv_mask_.size() != 5) {
            throw std::runtime_error("fixed step0 auxiliary tensor shape mismatch");
        }
    }

    void run_once(const float* audio, const float* channel, const float* time, DirectLiveEncoderProfile* profile = nullptr) const {
        preencoder_output_.resize(5 * 1024);
        stack_output_.resize(5 * 1024);
        next_channel_.resize(24 * 56 * 1024);
        next_time_.resize(24 * 1024 * 8);
        outputs_.resize(1024 * 4);
        auto mark = std::chrono::steady_clock::now();
        preencoder_.run_raw_config(audio, 33, 0, 5, preencoder_output_.data());
        if (profile != nullptr) {
            const auto now = std::chrono::steady_clock::now();
            profile->preencoder_ms += std::chrono::duration<double, std::milli>(now - mark).count();
            mark = now;
        }
        stack_.run_raw_full(
            preencoder_output_.data(), pos_enc_.data(), channel, time, attn_mask_.data(), conv_mask_.data(), 5, 121, 56, 8,
            stack_output_.data(), next_channel_.data(), next_time_.data(), profile == nullptr ? nullptr : &profile->layer_phases_ms,
            profile == nullptr ? nullptr : &profile->conv_phases_ms);
        if (profile != nullptr) {
            const auto now = std::chrono::steady_clock::now();
            profile->stack_total_ms += std::chrono::duration<double, std::milli>(now - mark).count();
            mark = now;
        }
        // Step0 final graph keeps the first four encoded frames from the 5-frame bootstrap stack output.
        for (std::size_t t = 0; t < 4; ++t) {
            for (std::size_t d = 0; d < 1024; ++d) outputs_[d * 4 + t] = stack_output_[t * 1024 + d];
        }
        if (profile != nullptr) {
            const auto now = std::chrono::steady_clock::now();
            profile->final_transpose_ms += std::chrono::duration<double, std::milli>(now - mark).count();
        }
    }

    py::dict make_result_dict() const {
        py::dict result;
        result["outputs"] = vector_to_array(outputs_, {1, 1024, 4});
        result["encoded_lengths"] = int64_vector_to_array({4}, {1});
        result["cache_last_channel_next"] = vector_to_array(next_channel_, {1, 24, 56, 1024});
        result["cache_last_time_next"] = vector_to_array(next_time_, {1, 24, 1024, 8});
        result["cache_last_channel_next_len"] = int64_vector_to_array({5}, {1});
        return result;
    }

    std::string artifact_dir_;
    std::string graph_label_;
    mutable DirectPreencoderExperiment preencoder_;
    std::shared_ptr<DirectEncoderWeights> weights_;
    mutable DirectSteadyStackExperiment stack_;
    std::vector<float> pos_enc_, attn_mask_, conv_mask_;
    mutable std::vector<float> preencoder_output_, stack_output_, outputs_, next_channel_, next_time_;
};

class DirectMixedEncoderStreamingSession {
  public:
    DirectMixedEncoderStreamingSession(
        std::string artifact_dir,
        std::string weight_mode = "ffn1_s4_ffn2_fp32",
        bool projected_kv_cache = false,
        std::int64_t projected_kv_cache_refresh_interval = 0)
        : artifact_dir_(std::move(artifact_dir)),
          weights_(std::make_shared<DirectEncoderWeights>(artifact_dir_, "steady", 24, weight_mode)),
          step0_(artifact_dir_, "step0", weights_),
          steady_(artifact_dir_, "steady", weights_),
          projected_kv_cache_enabled_(projected_kv_cache),
          projected_kv_cache_refresh_interval_(projected_kv_cache_refresh_interval) {
        step0_.set_projected_kv_cache_enabled(false);
        steady_.set_projected_kv_cache_enabled(projected_kv_cache_enabled_);
        reset();
    }

    void reset() {
        is_first_chunk_ = true;
        cache_last_channel_.assign(channel_cache_size_, 0.0F);
        cache_last_time_.assign(time_cache_size_, 0.0F);
        next_channel_.resize(channel_cache_size_);
        next_time_.resize(time_cache_size_);
        output_.resize(output_size_);
        step0_audio_.resize(step0_audio_size_);
        cache_last_channel_len_ = 0;
        chunk_index_ = 0;
        steady_chunk_index_ = 0;
        step0_.reset_projected_kv_caches();
        steady_.reset_projected_kv_caches();
    }

    py::dict info() const {
        py::dict result;
        result["weight_mode"] = direct_weight_mode_label(weights_->weight_mode());
        result["owns_encoder_caches"] = true;
        result["returns_cache_tensors_to_python"] = false;
        result["step0_audio_contract"] = std::vector<std::size_t>{1, 128, 33};
        result["steady_audio_contract"] = std::vector<std::size_t>{1, 128, 41};
        result["step0_from_live_feature_buffer"] = "newest 33 frames from [1,128,41]";
        result["channel_cache_shape"] = std::vector<std::size_t>{1, 24, 56, 1024};
        result["time_cache_shape"] = std::vector<std::size_t>{1, 24, 1024, 8};
        result["output_shape"] = std::vector<std::size_t>{1, 1024, 4};
        result["uses_interpreter_in_timed_path"] = false;
        result["decoder_joint_included"] = false;
        result["projected_kv_cache_enabled"] = projected_kv_cache_enabled_;
        result["projected_kv_cache_refresh_interval"] = projected_kv_cache_refresh_interval_;
        result["projected_kv_cache_scope"] = "steady chunks after first steady full-KV initialization";
        return result;
    }

    py::dict run(py::array_t<float, py::array::c_style | py::array::forcecast> audio_signal) {
        const auto audio_info = audio_signal.request();
        if (audio_info.ndim != 3 || static_cast<std::size_t>(audio_info.shape[0]) != 1
            || static_cast<std::size_t>(audio_info.shape[1]) != 128 || static_cast<std::size_t>(audio_info.shape[2]) != 41) {
            throw std::runtime_error("streaming direct audio_signal must be [1,128,41]");
        }
        const auto* audio = static_cast<const float*>(audio_info.ptr);
        const auto started = std::chrono::steady_clock::now();
        const bool was_first = is_first_chunk_;
        DirectLiveEncoderProfile profile;
        double step0_audio_copy_ms = 0.0;
        if (is_first_chunk_) {
            const auto step0_copy_start = std::chrono::steady_clock::now();
            for (std::size_t c = 0; c < 128; ++c) {
                std::copy(audio + c * 41 + 8, audio + c * 41 + 41, step0_audio_.data() + c * 33);
            }
            const auto step0_copy_end = std::chrono::steady_clock::now();
            step0_audio_copy_ms = std::chrono::duration<double, std::milli>(step0_copy_end - step0_copy_start).count();
            step0_.run_raw_into(
                step0_audio_.data(), cache_last_channel_.data(), cache_last_time_.data(), output_.data(),
                next_channel_.data(), next_time_.data(), &profile);
            cache_last_channel_len_ = 5;
            is_first_chunk_ = false;
        } else {
            ++steady_chunk_index_;
            if (projected_kv_cache_enabled_ && projected_kv_cache_refresh_interval_ > 0
                && steady_chunk_index_ > 1
                && ((steady_chunk_index_ - 1) % projected_kv_cache_refresh_interval_) == 0) {
                steady_.reset_projected_kv_caches();
            }
            steady_.run_raw_into(
                audio, cache_last_channel_.data(), cache_last_time_.data(), output_.data(),
                next_channel_.data(), next_time_.data(), &profile);
            cache_last_channel_len_ = 56;
        }
        const auto cache_swap_start = std::chrono::steady_clock::now();
        cache_last_channel_.swap(next_channel_);
        cache_last_time_.swap(next_time_);
        const auto cache_swap_end = std::chrono::steady_clock::now();
        const double cache_swap_ms = std::chrono::duration<double, std::milli>(cache_swap_end - cache_swap_start).count();
        ++chunk_index_;
        const auto finished = std::chrono::steady_clock::now();
        const double elapsed_ms = std::chrono::duration<double, std::milli>(finished - started).count();

        py::dict result;
        result["outputs"] = vector_to_array(output_, {1, 1024, 4});
        result["encoded_lengths"] = int64_vector_to_array({4}, {1});
        result["cache_last_channel_next_len"] = int64_vector_to_array({cache_last_channel_len_}, {1});
        result["is_first_chunk"] = was_first;
        result["chunk_index"] = chunk_index_;
        result["encoder_ms"] = elapsed_ms;
        result["encoder_profile_ms"] = profile_to_dict(profile, step0_audio_copy_ms, cache_swap_ms, elapsed_ms);
        return result;
    }

  private:
    py::dict profile_to_dict(
        const DirectLiveEncoderProfile& profile,
        double step0_audio_copy_ms,
        double cache_swap_ms,
        double elapsed_ms) const {
        py::dict phases;
        phases["scratch_resize_ms"] = profile.layer_phases_ms[0];
        phases["ffn1_ms"] = profile.layer_phases_ms[1];
        phases["attn_norm_cache_ms"] = profile.layer_phases_ms[2];
        phases["attn_q_ms"] = profile.layer_phases_ms[3];
        phases["attn_k_ms"] = profile.layer_phases_ms[4];
        phases["attn_v_ms"] = profile.layer_phases_ms[5];
        phases["attn_pos_ms"] = profile.layer_phases_ms[6];
        phases["attn_core_ms"] = profile.layer_phases_ms[7];
        phases["attn_out_residual_ms"] = profile.layer_phases_ms[8];
        phases["conv_module_ms"] = profile.layer_phases_ms[9];
        phases["ffn2_ms"] = profile.layer_phases_ms[10];
        phases["final_norm_ms"] = profile.layer_phases_ms[11];
        phases["layer_output_copy_ms"] = profile.layer_phases_ms[12];
        phases["stack_cache_store_copy_ms"] = profile.layer_phases_ms[13];
        py::dict conv_phases;
        conv_phases["norm_ms"] = profile.conv_phases_ms[0];
        conv_phases["weight_materialize_ms"] = profile.conv_phases_ms[1];
        conv_phases["pointwise1_ms"] = profile.conv_phases_ms[2];
        conv_phases["glu_ms"] = profile.conv_phases_ms[3];
        conv_phases["cache_concat_ms"] = profile.conv_phases_ms[4];
        conv_phases["depthwise_ms"] = profile.conv_phases_ms[5];
        conv_phases["batchnorm_activation_ms"] = profile.conv_phases_ms[6];
        conv_phases["pointwise2_ms"] = profile.conv_phases_ms[7];
        double layer_phase_total_ms = 0.0;
        for (const double value : profile.layer_phases_ms) layer_phase_total_ms += value;
        double conv_phase_total_ms = 0.0;
        for (const double value : profile.conv_phases_ms) conv_phase_total_ms += value;
        py::dict result;
        result["step0_audio_copy_ms"] = step0_audio_copy_ms;
        result["preencoder_ms"] = profile.preencoder_ms;
        result["stack_total_ms"] = profile.stack_total_ms;
        result["final_transpose_ms"] = profile.final_transpose_ms;
        result["chunk_output_copy_ms"] = profile.chunk_copy_ms;
        result["cache_swap_ms"] = cache_swap_ms;
        result["layer_phase_total_ms"] = layer_phase_total_ms;
        result["conv_phase_total_ms"] = conv_phase_total_ms;
        result["measured_encoder_ms"] = elapsed_ms;
        result["layer_phases_ms"] = phases;
        result["conv_phases_ms"] = conv_phases;
        return result;
    }

    py::array_t<float> vector_to_array(const std::vector<float>& values, const std::vector<std::size_t>& shape) const {
        std::vector<py::ssize_t> py_shape;
        py_shape.reserve(shape.size());
        for (const auto dim : shape) py_shape.push_back(static_cast<py::ssize_t>(dim));
        py::array_t<float> out(py_shape);
        const auto info = out.request();
        std::copy(values.begin(), values.end(), static_cast<float*>(info.ptr));
        return out;
    }

    py::array_t<std::int64_t> int64_vector_to_array(const std::vector<std::int64_t>& values, const std::vector<std::size_t>& shape) const {
        std::vector<py::ssize_t> py_shape;
        py_shape.reserve(shape.size());
        for (const auto dim : shape) py_shape.push_back(static_cast<py::ssize_t>(dim));
        py::array_t<std::int64_t> out(py_shape);
        const auto info = out.request();
        std::copy(values.begin(), values.end(), static_cast<std::int64_t*>(info.ptr));
        return out;
    }

    std::string artifact_dir_;
    std::shared_ptr<DirectEncoderWeights> weights_;
    DirectStep0ChunkExperiment step0_;
    DirectSteadyChunkExperiment steady_;
    bool is_first_chunk_ = true;
    std::int64_t cache_last_channel_len_ = 0;
    std::int64_t chunk_index_ = 0;
    std::int64_t steady_chunk_index_ = 0;
    bool projected_kv_cache_enabled_ = false;
    std::int64_t projected_kv_cache_refresh_interval_ = 0;
    static constexpr std::size_t channel_cache_size_ = 24 * 56 * 1024;
    static constexpr std::size_t time_cache_size_ = 24 * 1024 * 8;
    static constexpr std::size_t output_size_ = 1024 * 4;
    static constexpr std::size_t step0_audio_size_ = 128 * 33;
    std::vector<float> cache_last_channel_, cache_last_time_, next_channel_, next_time_, output_, step0_audio_;
};

struct CachedNode {
    std::string op_type;
    std::string node_name;
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    // Cached attributes (pre-parsed)
    int axis = 0;
    int group = 1;
    float epsilon = 1.0e-5F;
    float alpha = 1.0F;
    float beta = 0.0F;
    std::vector<int> pads;
    std::vector<int> strides;
    std::vector<int> dilations;
    std::vector<int> perm;
    std::vector<int> split_sizes;
    // For Constant nodes
    std::string tensor_name;
    // For Cast nodes
    int to_type = 1; // FLOAT by default
    // For ConstantOfShape
    float fill_value = 0.0F;
    bool has_fill_tensor = false;
    std::string fill_tensor_name;
    // For Clip
    bool has_min = false;
    bool has_max = false;
    std::string min_input;
    std::string max_input;
};

class Int4EncoderPlan {
  public:
    Int4EncoderPlan(std::string artifact_dir, std::string graph_label)
        : artifact_dir_(std::move(artifact_dir)),
          graph_label_(std::move(graph_label)),
          manifest_(read_text_file(fs::path(artifact_dir_) / "manifest.json")),
          graph_(find_graph_object(manifest_, graph_label_)) {
        const auto nodes = split_top_level_objects(get_array_value(graph_, "nodes"));
        cached_nodes_.reserve(nodes.size());
        for (const auto node : nodes) {
            CachedNode cn;
            cn.op_type = std::string(get_string_value(node, "op_type"));
            cn.node_name = std::string(get_string_value(node, "name"));
            cn.inputs = parse_string_array(node, "inputs");
            cn.outputs = parse_string_array(node, "outputs");
            // Pre-parse common attributes
            try {
                const auto attrs = get_object_value(node, "attributes");
                cn.axis = get_int_value(attrs, "axis", 0);
                cn.group = get_int_value(attrs, "group", 1);
                cn.epsilon = get_float_value(attrs, "epsilon", 1.0e-5F);
                cn.alpha = get_float_value(attrs, "alpha", 1.0F);
                cn.beta = get_float_value(attrs, "beta", 0.0F);
                cn.to_type = get_int_value(attrs, "to", 1);
                cn.pads = parse_int_array_or(attrs, "pads", {});
                cn.strides = parse_int_array_or(attrs, "strides", {1});
                cn.dilations = parse_int_array_or(attrs, "dilations", {1});
                cn.perm = parse_int_array_or(attrs, "perm", {});
                cn.split_sizes = parse_int_array_or(attrs, "split", {});
            } catch (...) {}
            // Pre-resolve Constant tensor name
            if (cn.op_type == "Constant") {
                try {
                    cn.tensor_name = std::string(get_string_value(get_object_value(get_object_value(node, "attributes"), "value"), "tensor"));
                } catch (...) {}
            }
            // Pre-resolve ConstantOfShape fill
            if (cn.op_type == "ConstantOfShape") {
                try {
                    const auto attrs = get_object_value(node, "attributes");
                    cn.fill_tensor_name = std::string(get_string_value(get_object_value(attrs, "value"), "tensor"));
                    cn.has_fill_tensor = true;
                } catch (...) {}
            }
            // Pre-resolve Clip min/max
            if (cn.op_type == "Clip") {
                if (cn.inputs.size() > 1 && !cn.inputs[1].empty()) { cn.has_min = true; cn.min_input = cn.inputs[1]; }
                if (cn.inputs.size() > 2 && !cn.inputs[2].empty()) { cn.has_max = true; cn.max_input = cn.inputs[2]; }
            }
            cached_nodes_.push_back(std::move(cn));
        }
        // Preload every Constant tensor, ConstantOfShape fill, MatMulNBits linear,
        // and all initializer inputs (Conv/LayerNorm weights/biases etc.)
        // so encode_chunk does no disk I/O.
        std::unordered_set<std::string> computed_outputs;
        for (const auto& cn : cached_nodes_) {
            for (const auto& out : cn.outputs) computed_outputs.insert(out);
        }
        const std::unordered_set<std::string> runtime_inputs{
            "audio_signal", "length", "cache_last_channel", "cache_last_time", "cache_last_channel_len"};
        for (const auto& cn : cached_nodes_) {
            if (cn.op_type == "MatMulNBits") {
                auto linear = Int4Linear(fs::path(artifact_dir_), graph_label_, cn.node_name);
                // Keep packed int4 for low RSS. On-the-fly dequant + BLAS at execution.
                caches_.linears.emplace(cn.node_name, std::move(linear));
            } else if (cn.op_type == "Constant" && !cn.tensor_name.empty()) {
                if (!caches_.constants.count(cn.tensor_name))
                    caches_.constants.emplace(cn.tensor_name, load_numeric_plan_tensor(fs::path(artifact_dir_), graph_, cn.tensor_name));
            }
            // Preload ConstantOfShape fill tensors
            if (cn.has_fill_tensor && !cn.fill_tensor_name.empty() && !caches_.constants.count(cn.fill_tensor_name)) {
                caches_.constants.emplace(cn.fill_tensor_name, load_numeric_plan_tensor(fs::path(artifact_dir_), graph_, cn.fill_tensor_name));
            }
        }
        // Note: initializer inputs (Conv/LayerNorm weights) are loaded on-demand
        // through resolve() and cached after first access.
    }

    py::dict info() const {
        py::dict result;
        result["artifact_dir"] = artifact_dir_;
        result["graph_label"] = graph_label_;
        result["linear_count"] = caches_.linears.size();
        result["constant_count"] = caches_.constants.size();
        result["manifest_bytes"] = manifest_.size();
        return result;
    }

    std::unordered_map<std::string, PlanTensor> execute_cached(
        std::unordered_map<std::string, PlanTensor> values,
        const std::vector<std::string>& requested_outputs,
        int max_nodes) const {
        // Helper: resolve a tensor name from values map, constant cache, or disk.
        const auto resolve = [&](const std::string& name) -> const PlanTensor& {
            auto it = values.find(name);
            if (it != values.end()) return it->second;
            auto cit = caches_.constants.find(name);
            if (cit != caches_.constants.end()) {
                auto inserted = values.emplace(name, cit->second);
                return inserted.first->second;
            }
            auto loaded = load_numeric_plan_tensor(artifact_dir_, graph_, name);
            auto inserted = values.emplace(name, std::move(loaded));
            return inserted.first->second;
        };
        // Compute required values using cached nodes (no JSON parsing).
        std::unordered_set<std::string> required;
        {
            // Build reverse dependency map from cached nodes
            std::unordered_map<std::string, std::vector<std::size_t>> name_to_producers;
            for (std::size_t i = 0; i < cached_nodes_.size(); ++i) {
                for (const auto& out : cached_nodes_[i].outputs) {
                    name_to_producers[out].push_back(i);
                }
            }
            std::unordered_set<std::size_t> needed_nodes;
            std::vector<std::string> frontier;
            for (const auto& name : requested_outputs) {
                frontier.push_back(name);
            }
            while (!frontier.empty()) {
                const std::string name = std::move(frontier.back());
                frontier.pop_back();
                if (required.contains(name)) continue;
                required.insert(name);
                auto it = name_to_producers.find(name);
                if (it == name_to_producers.end()) continue;
                for (const auto idx : it->second) {
                    if (needed_nodes.contains(idx)) continue;
                    needed_nodes.insert(idx);
                    for (const auto& inp : cached_nodes_[idx].inputs) {
                        if (!inp.empty() && !required.contains(inp)) {
                            frontier.push_back(inp);
                        }
                    }
                }
            }
        }
        const std::size_t limit = max_nodes < 0 ? cached_nodes_.size()
                                                 : std::min(cached_nodes_.size(), static_cast<std::size_t>(max_nodes));
        std::size_t executed = 0, skipped = 0;
        for (std::size_t i = 0; i < limit; ++i) {
            const auto& cn = cached_nodes_[i];
            if (cn.outputs.empty()) { ++skipped; continue; }
            if (std::none_of(cn.outputs.begin(), cn.outputs.end(),
                             [&](const std::string& o) { return required.contains(o); })) {
                ++skipped; continue;
            }
            ++executed;
            const auto& op = cn.op_type;
            try {
            if (op == "Constant") {
                if (!cn.tensor_name.empty()) {
                    auto it = caches_.constants.find(cn.tensor_name);
                    if (it != caches_.constants.end()) values[cn.outputs[0]] = it->second;
                }
            } else if (op == "Shape") {
                values[cn.outputs[0]] = shape_plan_tensor(values.at(cn.inputs[0]));
            } else if (op == "Gather") {
                values[cn.outputs[0]] = gather_plan_tensor(
                    resolve(cn.inputs[0]),
                    resolve(cn.inputs[1]), cn.axis);
            } else if (op == "Concat") {
                std::vector<PlanTensor> ci;
                ci.reserve(cn.inputs.size());
                for (const auto& inp : cn.inputs) ci.push_back(resolve(inp));
                values[cn.outputs[0]] = concat_plan_tensors(ci, cn.axis);
            } else if (op == "Reshape") {
                values[cn.outputs[0]] = reshape_plan_tensor(
                    resolve(cn.inputs[0]),
                    resolve(cn.inputs[1]));
            } else if (op == "Transpose") {
                values[cn.outputs[0]] = transpose_plan_tensor(values.at(cn.inputs[0]), cn.perm);
            } else if (op == "Slice") {
                PlanTensor axes_v, steps_v;
                const PlanTensor *axes_p = nullptr, *steps_p = nullptr;
                if (cn.inputs.size() > 3 && !cn.inputs[3].empty()) { axes_v = resolve(cn.inputs[3]); axes_p = &axes_v; }
                if (cn.inputs.size() > 4 && !cn.inputs[4].empty()) { steps_v = resolve(cn.inputs[4]); steps_p = &steps_v; }
                values[cn.outputs[0]] = slice_plan_tensor(
                    resolve(cn.inputs[0]),
                    resolve(cn.inputs[1]),
                    resolve(cn.inputs[2]), axes_p, steps_p);
            } else if (op == "Expand") {
                values[cn.outputs[0]] = expand_plan_tensor(
                    resolve(cn.inputs[0]),
                    resolve(cn.inputs[1]));
            } else if (op == "Tile") {
                values[cn.outputs[0]] = tile_plan_tensor(
                    resolve(cn.inputs[0]),
                    resolve(cn.inputs[1]));
            } else if (op == "Unsqueeze") {
                values[cn.outputs[0]] = unsqueeze_plan_tensor(
                    resolve(cn.inputs[0]),
                    resolve(cn.inputs[1]));
            } else if (op == "Squeeze") {
                PlanTensor axes_v;
                const PlanTensor* axes_p = nullptr;
                if (cn.inputs.size() > 1 && !cn.inputs[1].empty()) { axes_v = resolve(cn.inputs[1]); axes_p = &axes_v; }
                values[cn.outputs[0]] = squeeze_plan_tensor(resolve(cn.inputs[0]), axes_p);
            } else if (op == "Cast") {
                values[cn.outputs[0]] = values.at(cn.inputs[0]);
            } else if (op == "ConstantOfShape") {
                float fv = 0.0F;
                if (cn.has_fill_tensor) {
                    auto it = caches_.constants.find(cn.fill_tensor_name);
                    if (it != caches_.constants.end() && !it->second.values.empty()) fv = it->second.values[0];
                }
                values[cn.outputs[0]] = constant_of_shape_plan_tensor(values.at(cn.inputs[0]), fv);
            } else if (op == "Range") {
                values[cn.outputs[0]] = range_plan_tensor(values.at(cn.inputs[0]), values.at(cn.inputs[1]), values.at(cn.inputs[2]));
            } else if (op == "LayerNormalization") {
                const PlanTensor& wt = resolve(cn.inputs[1]);
                const PlanTensor& bt = resolve(cn.inputs[2]);
                values[cn.outputs[0]] = layer_norm_plan_tensor(values.at(cn.inputs[0]), wt.values, bt.values, cn.epsilon);
            } else if (op == "MatMulNBits") {
                const auto& source = values.at(cn.inputs[0]);
                const auto ss = source.dims();
                if (ss.empty()) throw std::runtime_error("MatMulNBits input must have rank >= 1");
                const std::size_t k = ss.back();
                const std::size_t rows = source.values.size() / k;
                auto it = caches_.linears.find(cn.node_name);
                if (it == caches_.linears.end()) throw std::runtime_error("MatMulNBits linear not in cache");
                auto& linear = it->second;
                PlanTensor output;
                auto os = ss;
                os.back() = linear.output_size();
                output.set_shape(os);
                output.values.resize(rows * linear.output_size());
                linear.run_into(source.values.data(), rows, k, output.values.data());
                values[cn.outputs[0]] = std::move(output);
            } else if (op == "Sigmoid") {
                PlanTensor output = values.at(cn.inputs[0]);
                for (float& v : output.values) v = 1.0F / (1.0F + std::exp(-v));
                values[cn.outputs[0]] = std::move(output);
            } else if (op == "MatMul") {
                values[cn.outputs[0]] = matmul_plan_tensor(
                    resolve(cn.inputs[0]),
                    resolve(cn.inputs[1]));
            } else if (op == "Softmax") {
                values[cn.outputs[0]] = softmax_plan_tensor(values.at(cn.inputs[0]));
            } else if (op == "Split") {
                const auto split_outputs = split_plan_tensor(values.at(cn.inputs[0]), cn.outputs.size(), cn.axis);
                for (std::size_t j = 0; j < cn.outputs.size(); ++j) values[cn.outputs[j]] = split_outputs[j];
            } else if (op == "Conv") {
                const PlanTensor& wt = values.contains(cn.inputs[1]) ? values.at(cn.inputs[1])
                                                                      : load_numeric_plan_tensor(artifact_dir_, graph_, cn.inputs[1]);
                PlanTensor bias;
                const PlanTensor* bp = nullptr;
                if (cn.inputs.size() > 2 && !cn.inputs[2].empty()) {
                    bias = values.contains(cn.inputs[2]) ? values.at(cn.inputs[2]) : load_numeric_plan_tensor(artifact_dir_, graph_, cn.inputs[2]);
                    bp = &bias;
                }
                values[cn.outputs[0]] = conv_plan_tensor(values.at(cn.inputs[0]), wt, bp, cn.group, cn.pads, cn.strides, cn.dilations);
            } else if (op == "Pad") {
                float pv = 0.0F;
                if (cn.inputs.size() > 2 && !cn.inputs[2].empty())
                    pv = resolve(cn.inputs[2]).values[0];
                values[cn.outputs[0]] = pad_plan_tensor(
                    resolve(cn.inputs[0]),
                    resolve(cn.inputs[1]), pv);
            } else if (op == "Neg" || op == "Relu" || op == "Not") {
                values[cn.outputs[0]] = unary_plan_tensor(values.at(cn.inputs[0]), op);
            } else if (op == "Clip") {
                const PlanTensor* mn = cn.has_min ? &values.at(cn.min_input) : nullptr;
                const PlanTensor* mx = cn.has_max ? &values.at(cn.max_input) : nullptr;
                values[cn.outputs[0]] = clip_plan_tensor(values.at(cn.inputs[0]), mn, mx);
            } else if (op == "Where") {
                values[cn.outputs[0]] = where_plan_tensor(
                    resolve(cn.inputs[0]),
                    resolve(cn.inputs[1]),
                    resolve(cn.inputs[2]));
            } else if (op == "Add" || op == "Mul" || op == "Sub" || op == "Div" ||
                       op == "Equal" || op == "Less" || op == "LessOrEqual" ||
                       op == "GreaterOrEqual" || op == "And") {
                values[cn.outputs[0]] = binary_plan_tensor(
                    resolve(cn.inputs[0]),
                    resolve(cn.inputs[1]), op);
            } else {
                throw std::runtime_error("unsupported op in cached executor: " + op);
            }
            } catch (const std::exception& e) {
                throw std::runtime_error("node " + std::to_string(i) + " [" + op + "] " + cn.node_name + ": " + e.what());
            }
        }
        return values;
    }

    py::dict encode_chunk(py::dict inputs, py::object output_names, int max_nodes) {
        std::unordered_map<std::string, PlanTensor> values;
        for (const auto item : inputs) {
            const std::string name = py::cast<std::string>(item.first);
            auto array = py::cast<py::array_t<float, py::array::c_style | py::array::forcecast>>(item.second);
            values[name] = make_plan_tensor_from_buffer(array.request());
        }
        std::vector<std::string> requested_outputs;
        if (output_names.is_none()) {
            requested_outputs = parse_string_array(graph_, "output_names");
        } else {
            requested_outputs = py::cast<std::vector<std::string>>(output_names);
        }
        values = execute_cached(std::move(values), requested_outputs, max_nodes);
        py::dict result;
        for (const auto& name : requested_outputs) {
            result[py::str(name)] = plan_tensor_to_array(values.at(name));
        }
        return result;
    }

    py::dict dependency_info(std::vector<std::string> output_names, int max_nodes) const {
        const auto nodes = split_top_level_objects(get_array_value(graph_, "nodes"));
        if (output_names.empty()) {
            output_names = parse_string_array(graph_, "output_names");
        }
        const auto required = required_values_for_outputs(nodes, output_names, max_nodes);
        const std::size_t limit = max_nodes < 0 ? nodes.size() : std::min(nodes.size(), static_cast<std::size_t>(max_nodes));
        py::dict required_ops;
        std::size_t required_nodes = 0;
        for (std::size_t index = 0; index < limit; ++index) {
            const auto node = nodes[index];
            const auto outputs = parse_string_array(node, "outputs");
            const bool needed = std::any_of(outputs.begin(), outputs.end(), [&](const std::string& output) {
                return required.contains(output);
            });
            if (!needed) {
                continue;
            }
            ++required_nodes;
            const std::string op_type = get_string_value(node, "op_type");
            const py::str key(op_type);
            required_ops[key] = required_ops.contains(key) ? required_ops[key].cast<int>() + 1 : 1;
        }
        py::dict result;
        result["graph_label"] = graph_label_;
        result["prefix_node_count"] = limit;
        result["required_node_count"] = required_nodes;
        result["skipped_node_count"] = limit - required_nodes;
        result["required_value_count"] = required.size();
        result["required_ops"] = required_ops;
        return result;
    }

  private:
    std::string artifact_dir_;
    std::string graph_label_;
    std::string manifest_;
    std::string_view graph_;
    PlanExecutorCaches caches_;
    std::vector<CachedNode> cached_nodes_;
};

}  // namespace

PYBIND11_MODULE(_nemotron_int4_encoder, module) {
    module.doc() = "Optional no-ORT Nemotron int4 encoder primitive foundation";
    py::class_<Int4Linear>(module, "Int4Linear")
        .def(py::init<fs::path, std::string, std::size_t>(), py::arg("artifact_dir"), py::arg("graph_label") = "steady",
             py::arg("matmul_index") = 0)
        .def(py::init<fs::path, std::string, const std::string&>(), py::arg("artifact_dir"),
             py::arg("graph_label"), py::arg("node_name"))
        .def("info", &Int4Linear::info)
        .def("run", &Int4Linear::run, py::arg("input"));
    py::class_<FeedForwardResidualSlice>(module, "FeedForwardResidualSlice")
        .def(
            py::init<fs::path, std::string, std::string, std::string, std::string, std::string, float, float>(),
            py::arg("artifact_dir"), py::arg("graph_label"), py::arg("layer_norm_weight"),
            py::arg("layer_norm_bias"), py::arg("linear1_node"), py::arg("linear2_node"),
            py::arg("residual_scale") = 0.5F, py::arg("layer_norm_epsilon") = 1.0e-5F)
        .def("info", &FeedForwardResidualSlice::info)
        .def("run", &FeedForwardResidualSlice::run, py::arg("input"));
    module.def(
        "linear_from_artifact", &linear_from_artifact, py::arg("artifact_dir"), py::arg("input"),
        py::arg("graph_label") = "steady", py::arg("matmul_index") = 0,
        "Load one MatMulNBits primitive from an artifact and run a float32 [M,K] input through it.");
    module.def(
        "feed_forward_residual_from_artifact", &feed_forward_residual_from_artifact, py::arg("artifact_dir"),
        py::arg("input"), py::arg("graph_label"), py::arg("layer_norm_weight"), py::arg("layer_norm_bias"),
        py::arg("linear1_node"), py::arg("linear2_node"), py::arg("residual_scale") = 0.5F,
        py::arg("layer_norm_epsilon") = 1.0e-5F,
        "Run a LayerNorm -> int4 linear -> SiLU -> int4 linear -> scaled residual block slice.");
    module.def(
        "graph_plan_info", &graph_plan_info, py::arg("artifact_dir"), py::arg("graph_label") = "steady",
        "Summarize a custom artifact graph execution plan without ONNX or ONNX Runtime.");
    module.def(
        "graph_plan_constant_info", &graph_plan_constant_info, py::arg("artifact_dir"),
        py::arg("graph_label") = "steady",
        "Materialize Constant-node tensor payload metadata from a graph execution plan.");
    module.def(
        "execute_plan_subset", &execute_plan_subset, py::arg("artifact_dir"), py::arg("graph_label"),
        py::arg("input"),
        "Execute a single-input custom graph-plan subset and return the first graph output.");
    module.def(
        "execute_plan_subset_named", &execute_plan_subset_named, py::arg("artifact_dir"), py::arg("graph_label"),
        py::arg("inputs"), py::arg("output_names") = py::none(), py::arg("max_nodes") = -1,
        "Execute a named-input custom graph-plan subset and return requested tensors as a dict.");
    module.def(
        "graph_plan_dependency_info", &graph_plan_dependency_info, py::arg("artifact_dir"),
        py::arg("graph_label") = "steady", py::arg("output_names") = std::vector<std::string>{},
        py::arg("max_nodes") = -1,
        "Report dependency-pruned node counts for requested graph-plan outputs.");
    py::class_<DirectPreencoderExperiment>(module, "DirectPreencoderExperiment")
        .def(py::init<std::string, std::string, bool>(), py::arg("artifact_dir"),
             py::arg("graph_label") = "steady", py::arg("precompute_projection") = true,
             "Fixed-schedule no-ORT steady preencoder experiment for audio_signal [1,128,41] -> [1,4,1024].")
        .def("info", &DirectPreencoderExperiment::info)
        .def("run", &DirectPreencoderExperiment::run, py::arg("audio_signal"))
        .def("benchmark", &DirectPreencoderExperiment::benchmark, py::arg("audio_signal"),
             py::arg("iterations") = 20, py::arg("warmup") = 3,
             "Run the direct preencoder repeatedly inside C++ and return aggregate timing.");
    py::class_<DirectLayer0Experiment>(module, "DirectLayer0Experiment")
        .def(py::init<std::string, std::string, bool, std::size_t>(), py::arg("artifact_dir"),
             py::arg("graph_label") = "steady", py::arg("precompute_linears") = false,
             py::arg("layer_index") = 0,
             "Direct, model-specific steady layer experiment that bypasses the graph interpreter.")
        .def(py::init<std::string, std::string, std::string, std::size_t>(), py::arg("artifact_dir"),
             py::arg("graph_label") = "steady", py::arg("weight_mode") = "all_packed", py::arg("layer_index") = 0,
             "Direct steady layer experiment with explicit linears weight mode.")
        .def("info", &DirectLayer0Experiment::info)
        .def(
            "run", &DirectLayer0Experiment::run, py::arg("x"), py::arg("pos_enc"), py::arg("channel_cache"),
            py::arg("time_cache"), py::arg("attn_mask"), py::arg("conv_mask"))
        .def(
            "benchmark", &DirectLayer0Experiment::benchmark, py::arg("x"), py::arg("pos_enc"),
            py::arg("channel_cache"), py::arg("time_cache"), py::arg("attn_mask"), py::arg("conv_mask"),
            py::arg("iterations") = 20, py::arg("warmup") = 3,
            "Run the direct layer repeatedly inside C++ and return aggregate timing without per-iteration Python overhead.")
        .def(
            "profile", &DirectLayer0Experiment::profile, py::arg("x"), py::arg("pos_enc"),
            py::arg("channel_cache"), py::arg("time_cache"), py::arg("attn_mask"), py::arg("conv_mask"),
            py::arg("iterations") = 5, py::arg("warmup") = 1,
            "Run a representative direct layer with C++-internal phase timing.");
    py::class_<DirectEncoderWeights, std::shared_ptr<DirectEncoderWeights>>(module, "DirectEncoderWeights")
        .def(py::init<std::string, std::string, std::size_t, std::string>(), py::arg("artifact_dir"),
             py::arg("graph_label") = "steady", py::arg("layer_count") = 24,
             py::arg("weight_mode") = "all_predequant",
             "Shared immutable direct encoder model weights; reuse across per-stream/session objects.")
        .def("info", &DirectEncoderWeights::info);
    py::class_<DirectSteadyStackExperiment>(module, "DirectSteadyStackExperiment")
        .def(py::init<std::string, std::string, std::size_t, bool>(), py::arg("artifact_dir"),
             py::arg("graph_label") = "steady", py::arg("layer_count") = 24,
             py::arg("precompute_linears") = true,
             "Direct fixed-schedule steady layer-stack benchmark with no interpreter dispatch in the timed path.")
        .def(py::init<std::string, std::string, std::size_t, std::string>(), py::arg("artifact_dir"),
             py::arg("graph_label") = "steady", py::arg("layer_count") = 24,
             py::arg("weight_mode") = "all_predequant",
             "Direct fixed-schedule steady layer-stack benchmark with explicit linears weight mode.")
        .def(py::init<std::shared_ptr<const DirectEncoderWeights>>(), py::arg("weights"),
             "Direct fixed-schedule steady layer-stack benchmark sharing immutable model weights.")
        .def("info", &DirectSteadyStackExperiment::info)
        .def(
            "benchmark", &DirectSteadyStackExperiment::benchmark, py::arg("x"), py::arg("pos_enc"),
            py::arg("channel_cache"), py::arg("time_cache"), py::arg("attn_mask"), py::arg("conv_mask"),
            py::arg("iterations") = 10, py::arg("warmup") = 2,
            "Run a direct fixed-schedule layer stack repeatedly inside C++ and return aggregate timing.");
    py::class_<DirectSteadyChunkExperiment>(module, "DirectSteadyChunkExperiment")
        .def(py::init<std::string, std::string, std::string>(), py::arg("artifact_dir"),
             py::arg("graph_label") = "steady", py::arg("weight_mode") = "ffn_predequant",
             "Fixed-schedule no-ORT steady encoder chunk experiment.")
        .def(py::init<std::string, std::string, std::shared_ptr<DirectEncoderWeights>>(), py::arg("artifact_dir"),
             py::arg("graph_label"), py::arg("weights"),
             "Fixed-schedule no-ORT steady encoder chunk experiment sharing immutable encoder weights.")
        .def("info", &DirectSteadyChunkExperiment::info)
        .def("run", &DirectSteadyChunkExperiment::run, py::arg("audio_signal"), py::arg("length"),
             py::arg("cache_last_channel"), py::arg("cache_last_time"), py::arg("cache_last_channel_len"))
        .def("benchmark", &DirectSteadyChunkExperiment::benchmark, py::arg("audio_signal"), py::arg("length"),
             py::arg("cache_last_channel"), py::arg("cache_last_time"), py::arg("cache_last_channel_len"),
             py::arg("iterations") = 3, py::arg("warmup") = 1,
             "Run the direct steady chunk repeatedly inside C++ and return aggregate timing.");
    py::class_<DirectStep0ChunkExperiment>(module, "DirectStep0ChunkExperiment")
        .def(py::init<std::string, std::string, std::string>(), py::arg("artifact_dir"),
             py::arg("graph_label") = "step0", py::arg("weight_mode") = "ffn_predequant",
             "Fixed-schedule no-ORT first-chunk step0 encoder experiment.")
        .def(py::init<std::string, std::string, std::shared_ptr<DirectEncoderWeights>>(), py::arg("artifact_dir"),
             py::arg("graph_label"), py::arg("weights"),
             "Fixed-schedule no-ORT first-chunk step0 encoder experiment sharing immutable encoder weights.")
        .def("info", &DirectStep0ChunkExperiment::info)
        .def("run", &DirectStep0ChunkExperiment::run, py::arg("audio_signal"), py::arg("length"),
             py::arg("cache_last_channel"), py::arg("cache_last_time"), py::arg("cache_last_channel_len"))
        .def("benchmark", &DirectStep0ChunkExperiment::benchmark, py::arg("audio_signal"), py::arg("length"),
             py::arg("cache_last_channel"), py::arg("cache_last_time"), py::arg("cache_last_channel_len"),
             py::arg("iterations") = 3, py::arg("warmup") = 1,
             "Run the direct step0 chunk repeatedly inside C++ and return aggregate timing.");
    py::class_<DirectDecoderJointStep>(module, "DirectDecoderJointStep")
        .def(py::init<std::string>(), py::arg("artifact_dir"),
             "Native no-ORT one-step Nemotron decoder/joint loaded from a simple artifact export.")
        .def("info", &DirectDecoderJointStep::info)
        .def("clear_enc_proj_cache", &DirectDecoderJointStep::clear_enc_proj_cache,
             "Invalidate the cached encoder projection so the next run() recomputes it.")
        .def("run", &DirectDecoderJointStep::run, py::arg("encoder_outputs"), py::arg("targets"),
             py::arg("target_length"), py::arg("input_states_1"), py::arg("input_states_2"))
        .def("run_argmax", &DirectDecoderJointStep::run_argmax, py::arg("encoder_outputs"), py::arg("targets"),
             py::arg("target_length"), py::arg("input_states_1"), py::arg("input_states_2"));
    py::class_<DirectMixedEncoderStreamingSession>(module, "DirectMixedEncoderStreamingSession")
        .def(py::init<std::string, std::string, bool, std::int64_t>(), py::arg("artifact_dir"),
             py::arg("weight_mode") = "ffn1_s4_ffn2_fp32", py::arg("projected_kv_cache") = false,
             py::arg("projected_kv_cache_refresh_interval") = 0,
             "Stateful no-ORT direct encoder streaming session that owns caches inside C++ and returns only encoder outputs.")
        .def("info", &DirectMixedEncoderStreamingSession::info)
        .def("reset", &DirectMixedEncoderStreamingSession::reset)
        .def("run", &DirectMixedEncoderStreamingSession::run, py::arg("audio_signal"));
    py::class_<Int4EncoderPlan>(module, "Int4EncoderPlan")
        .def(py::init<std::string, std::string>(), py::arg("artifact_dir"), py::arg("graph_label") = "steady",
             "Preload all graph-plan weights and constants for no-disk-I/O chunk execution.")
        .def("info", &Int4EncoderPlan::info)
        .def("encode_chunk", &Int4EncoderPlan::encode_chunk, py::arg("inputs"),
             py::arg("output_names") = py::none(), py::arg("max_nodes") = -1,
             "Execute a named-input encoder chunk from preloaded weights and return requested outputs.")
        .def("dependency_info", &Int4EncoderPlan::dependency_info, py::arg("output_names") = std::vector<std::string>{},
             py::arg("max_nodes") = -1,
             "Report dependency-pruned node counts for requested outputs using the preloaded plan.");
    module.def(
        "graph_plan_coverage_info", &graph_plan_coverage_info, py::arg("artifact_dir"),
        py::arg("graph_label") = "steady",
        "Report which graph-plan nodes are covered by the current no-ORT C++ interpreter subset.");
    module.def(
        "conv1d_reference", &conv1d_reference, py::arg("input"), py::arg("weight"), py::arg("bias") = py::none(),
        py::arg("groups") = 1, py::arg("pad_left") = 0, py::arg("pad_right") = 0, py::arg("stride") = 1,
        py::arg("dilation") = 1,
        "Correctness-first Conv1D kernel for pointwise/grouped/depthwise encoder conv work.");
    module.def(
        "conv2d_reference", &conv2d_reference, py::arg("input"), py::arg("weight"), py::arg("bias") = py::none(),
        py::arg("groups") = 1, py::arg("pads") = std::array<int, 4>{0, 0, 0, 0},
        py::arg("strides") = std::array<int, 2>{1, 1}, py::arg("dilations") = std::array<int, 2>{1, 1},
        "Correctness-first Conv2D kernel for pre-encoder grouped/depthwise conv work.");
    module.def("build_info", []() {
        py::dict result;
        result["cxx_standard"] = 202002L;
        result["onnxruntime"] = false;
        result["blas_backend"] = NEMOTRON_INT4_BLAS_BACKEND;
        result["scope"] = "weight-only int4 linear and feed-forward residual slice primitives";
        return result;
    });
}
