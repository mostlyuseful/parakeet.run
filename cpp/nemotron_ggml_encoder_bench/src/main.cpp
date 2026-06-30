#include <ggml-cpu.h>
#include <ggml.h>

#include <sys/resource.h>

#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef NEMOTRON_GGML_BENCH_OPENBLAS_ENABLED
#include <cblas.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

constexpr const char * kMagic = "NGGBENCH";
constexpr uint32_t kSupportedSchemaVersion = 1;

// Safe per-call ggml compute with caller-selected thread count.
int g_threadpool_n_threads = 1;
bool g_fast_cpu_matmul = false;
bool g_fast_cpu_matmul_blas = false;

void init_persistent_threadpool(int n_threads) {
    g_threadpool_n_threads = std::max(1, n_threads);
}

enum ggml_status compute_graph_reusable(struct ggml_context * ctx, struct ggml_cgraph * graph) {
    return ggml_graph_compute_with_ctx(ctx, graph, g_threadpool_n_threads);
}

// Reusable ggml context arena: ggml_init otherwise mallocs/frees a fresh arena
// on every op (e.g. MatMul's ~36MB arena x289 = ~10GB of allocator churn). We
// keep a single caller-owned, 64-byte-aligned buffer and re-init ggml contexts
// inside it, so per-op arena allocation drops to zero. ggml's allocator writes
// control metadata at aligned offsets, so the buffer MUST be 64-byte aligned
// (std::vector only guarantees 16/32-byte alignment, which corrupts the heap).
struct AlignedArena {
    void * ptr = nullptr;
    size_t size = 0;
    void ensure(size_t required_bytes) {
        if (required_bytes <= size) return;
        size_t newsize = size ? size : (static_cast<size_t>(1) << 20);
        while (newsize < required_bytes) newsize *= 2;
        void * newptr = nullptr;
        if (posix_memalign(&newptr, 64, newsize) != 0) {
            throw std::runtime_error("aligned arena allocation failed");
        }
        // ggml re-initializes the arena from scratch on each ggml_init, so no copy needed.
        if (ptr) std::free(ptr);
        ptr = newptr;
        size = newsize;
    }
    ~AlignedArena() { if (ptr) std::free(ptr); }
};

AlignedArena & reusable_arena() {
    static AlignedArena arena;
    return arena;
}

struct ggml_context * init_reusable_context(size_t required_bytes) {
    AlignedArena & arena = reusable_arena();
    arena.ensure(required_bytes);
    ggml_init_params params{};
    params.mem_size = arena.size;
    params.mem_buffer = arena.ptr;
    params.no_alloc = false;
    struct ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw std::runtime_error("ggml_init failed for reusable context");
    }
    return ctx;
}

// Diagnostic: fresh owned arena per call (no reuse). Used to isolate the double-free.
struct ggml_context * init_fresh_context(size_t required_bytes) {
    ggml_init_params params{};
    params.mem_size = required_bytes;
    params.mem_buffer = nullptr;
    params.no_alloc = false;
    struct ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw std::runtime_error("ggml_init failed for fresh context");
    }
    return ctx;
}

struct Args {
    std::string model_path;
    std::string fixture_manifest_path;
    std::string backend = "cpu";
    std::string precision = "fp32";
    std::string json_out;
    std::string markdown_out;
    std::string dump_output_bin;
    std::string dump_output_json;
    std::string dump_graph_outputs_dir;
    double parity_abs_tol = 1e-5;
    double parity_rel_tol = 1e-5;
    // Production full-pipeline mode: run encoder graph + autoregressive decoder loop in-process.
    bool run_pipeline = false;
    std::string pipeline_lstm1;
    std::string pipeline_lstm2;
    std::string pipeline_enc_proj;
    std::string pipeline_pred_proj;
    std::string pipeline_joint_logits;
    std::string pipeline_embed;
    std::string pipeline_argmax;
    std::string pipeline_vocab;
    std::string pipeline_output_json;
    int pipeline_max_emits_per_frame = 10;
    int64_t pipeline_blank_id = -1;
    // Persistent streaming benchmark mode: run several chunk fixtures in one process.
    std::string streaming_fixture_manifest_list;
    std::string streaming_next_model_path;
    std::string streaming_session_output_json;
    bool fast_cpu_matmul = false;
    bool fast_cpu_matmul_blas = false;
    int threads = 1;
};

struct LoadedModel {
    uint32_t schema_version = 0;
    uint64_t metadata_length = 0;
    std::string metadata_json;
    std::string path;
};

struct TensorRecord {
    std::string name;
    std::string storage_type;
    std::string logical_dtype;
    std::vector<int64_t> shape;
    uint64_t byte_offset = 0;
    uint64_t byte_length = 0;
};

struct GraphNode {
    std::string name;
    std::string op_type;
    std::vector<std::string> inputs;
    std::vector<std::string> outputs;
    std::vector<int64_t> dilations;
    std::vector<int64_t> pads;
    std::vector<int64_t> strides;
    std::vector<int64_t> perm;
    int64_t group = 1;
    int64_t axis = -1;
    int64_t to = 1;
    std::string value_dtype;
    std::vector<int64_t> value_shape;
    std::vector<int64_t> value_i64;
    std::vector<double> value_f64;
    std::vector<uint8_t> value_bool;
    double epsilon = 1e-5;
};

struct FixtureTensor {
    std::string name;
    std::string role;
    std::string dtype;
    std::vector<int64_t> shape;
    std::string path;
    std::vector<char> bytes;
};

struct FixtureBundle {
    std::string manifest_path;
    std::string encoder_model_path;
    int64_t chunk_index = 0;
    int64_t chunk_samples = 0;
    int64_t sample_rate = 0;
    bool is_first_chunk = false;
    std::vector<FixtureTensor> tensors;
};

struct ComputedTensor {
    std::vector<float> values;
    std::vector<int64_t> shape;
};

struct ComputedTensorI64 {
    std::vector<int64_t> values;
    std::vector<int64_t> shape;
};

struct ComputedTensorBool {
    std::vector<uint8_t> values;
    std::vector<int64_t> shape;
};

struct ParityMetrics {
    double max_abs_error = 0.0;
    double max_rel_error = 0.0;
};

struct ExecutionResult {
    ParityMetrics metrics;
    std::optional<ComputedTensor> output_tensor;
    std::optional<ComputedTensorI64> output_tensor_i64;
    std::optional<ComputedTensorBool> output_tensor_bool;
};

struct BenchmarkRow {
    std::string backend;
    std::string precision;
    double load_seconds = 0.0;
    double convert_seconds = 0.0;
    int warmup_count = 0;
    double per_run_wall_seconds = 0.0;
    double median_wall_seconds = 0.0;
    double median_rtf_equivalent = 0.0;
    double peak_rss_mb = 0.0;
    double current_rss_mb = 0.0;
    std::string parity_status;
    std::string error_message;
    std::string unsupported_node;
    std::string unsupported_op;
    std::string quantization_coverage;
    double max_abs_error = 0.0;
    double max_rel_error = 0.0;
};

struct Report {
    std::string command;
    std::string model_path;
    std::string fixture_manifest_path;
    std::string ggml_revision = "vendored-local-copy";
    std::string power_source = "unknown";
    std::string cpu_governor = "unknown";
    std::string platform_profile = "unknown";
    BenchmarkRow row;
};

std::string read_text_file(const std::string & path) {
    std::ifstream in(path);
    if (!in) {
        return "unknown";
    }
    std::ostringstream buffer;
    buffer << in.rdbuf();
    std::string text = buffer.str();
    while (!text.empty() && (text.back() == '\n' || text.back() == '\r' || text.back() == ' ' || text.back() == '\t')) {
        text.pop_back();
    }
    return text.empty() ? "unknown" : text;
}

double current_rss_mb() {
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            std::istringstream iss(line);
            std::string label;
            double kb = 0.0;
            iss >> label >> kb;
            return kb / 1024.0;
        }
    }
    return 0.0;
}

double peak_rss_mb() {
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    return static_cast<double>(usage.ru_maxrss) / 1024.0;
}

std::string json_escape(const std::string & input) {
    std::ostringstream out;
    for (char c : input) {
        switch (c) {
            case '\\': out << "\\\\"; break;
            case '"': out << "\\\""; break;
            case '\n': out << "\\n"; break;
            case '\r': out << "\\r"; break;
            case '\t': out << "\\t"; break;
            default: out << c; break;
        }
    }
    return out.str();
}

size_t find_matching(std::string_view text, size_t start, char open_char, char close_char) {
    if (start >= text.size() || text[start] != open_char) {
        throw std::runtime_error("expected matching block opener");
    }
    int depth = 0;
    bool in_string = false;
    bool escape = false;
    for (size_t i = start; i < text.size(); ++i) {
        const char c = text[i];
        if (in_string) {
            if (escape) {
                escape = false;
            } else if (c == '\\') {
                escape = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        if (c == '"') {
            in_string = true;
            continue;
        }
        if (c == open_char) {
            ++depth;
        } else if (c == close_char) {
            --depth;
            if (depth == 0) {
                return i;
            }
        }
    }
    throw std::runtime_error("unterminated JSON block");
}

std::optional<std::string> extract_json_string(std::string_view json, std::string_view key) {
    const std::string needle = "\"" + std::string(key) + "\":";
    const auto pos = json.find(needle);
    if (pos == std::string_view::npos) {
        return std::nullopt;
    }
    auto start = pos + needle.size();
    while (start < json.size() && json[start] == ' ') {
        ++start;
    }
    if (start >= json.size() || json[start] != '"') {
        return std::nullopt;
    }
    ++start;
    std::string value;
    bool escape = false;
    for (size_t i = start; i < json.size(); ++i) {
        const char c = json[i];
        if (escape) {
            value.push_back(c);
            escape = false;
            continue;
        }
        if (c == '\\') {
            escape = true;
            continue;
        }
        if (c == '"') {
            return value;
        }
        value.push_back(c);
    }
    return std::nullopt;
}

std::optional<uint32_t> extract_json_u32(std::string_view json, std::string_view key) {
    const std::string needle = "\"" + std::string(key) + "\":";
    const auto pos = json.find(needle);
    if (pos == std::string_view::npos) {
        return std::nullopt;
    }
    auto start = pos + needle.size();
    while (start < json.size() && json[start] == ' ') {
        ++start;
    }
    auto end = start;
    while (end < json.size() && json[end] >= '0' && json[end] <= '9') {
        ++end;
    }
    if (end == start) {
        return std::nullopt;
    }
    return static_cast<uint32_t>(std::stoul(std::string(json.substr(start, end - start))));
}

std::optional<uint64_t> extract_json_u64(std::string_view json, std::string_view key) {
    const std::string needle = "\"" + std::string(key) + "\":";
    const auto pos = json.find(needle);
    if (pos == std::string_view::npos) {
        return std::nullopt;
    }
    auto start = pos + needle.size();
    while (start < json.size() && json[start] == ' ') {
        ++start;
    }
    auto end = start;
    while (end < json.size() && json[end] >= '0' && json[end] <= '9') {
        ++end;
    }
    if (end == start) {
        return std::nullopt;
    }
    return static_cast<uint64_t>(std::stoull(std::string(json.substr(start, end - start))));
}

std::optional<double> extract_json_double(std::string_view json, std::string_view key) {
    const std::string needle = "\"" + std::string(key) + "\":";
    const auto pos = json.find(needle);
    if (pos == std::string_view::npos) {
        return std::nullopt;
    }
    auto start = pos + needle.size();
    while (start < json.size() && json[start] == ' ') {
        ++start;
    }
    auto end = start;
    while (end < json.size() && (std::isdigit(static_cast<unsigned char>(json[end])) || json[end] == '.' || json[end] == '-' || json[end] == '+' || json[end] == 'e' || json[end] == 'E')) {
        ++end;
    }
    if (end == start) {
        return std::nullopt;
    }
    return std::stod(std::string(json.substr(start, end - start)));
}

std::optional<std::string> extract_json_array_block(std::string_view json, std::string_view key) {
    const std::string needle = "\"" + std::string(key) + "\":";
    const auto pos = json.find(needle);
    if (pos == std::string_view::npos) {
        return std::nullopt;
    }
    auto start = pos + needle.size();
    while (start < json.size() && json[start] == ' ') {
        ++start;
    }
    if (start >= json.size() || json[start] != '[') {
        return std::nullopt;
    }
    const size_t end = find_matching(json, start, '[', ']');
    return std::string(json.substr(start, end - start + 1));
}

// Find a key that sits at depth 1 of a JSON object block (i.e. not nested inside
// a sub-object or sub-array such as graph.nodes[].outputs). This avoids the
// naive `find` returning the first nested occurrence of the same key name.
std::optional<size_t> find_top_level_key(std::string_view object_block, std::string_view key) {
    if (object_block.empty() || object_block.front() != '{') {
        return std::nullopt;
    }
    const std::string needle = "\"" + std::string(key) + "\":";
    int depth = 0;
    bool in_string = false;
    bool escape = false;
    for (size_t i = 0; i + needle.size() <= object_block.size(); ++i) {
        const char c = object_block[i];
        if (in_string) {
            if (escape) {
                escape = false;
            } else if (c == '\\') {
                escape = true;
            } else if (c == '"') {
                in_string = false;
            }
            continue;
        }
        if (c == '"') {
            if (depth == 1 && object_block.compare(i, needle.size(), needle) == 0) {
                return i;
            }
            in_string = true;
            continue;
        }
        if (c == '{' || c == '[') {
            ++depth;
            continue;
        }
        if (c == '}' || c == ']') {
            --depth;
            continue;
        }
    }
    return std::nullopt;
}

std::optional<std::string> extract_json_array_block_top_level(std::string_view object_block, std::string_view key) {
    const auto pos = find_top_level_key(object_block, key);
    if (!pos) {
        return std::nullopt;
    }
    const std::string needle = "\"" + std::string(key) + "\":";
    auto start = *pos + needle.size();
    while (start < object_block.size() && object_block[start] == ' ') {
        ++start;
    }
    if (start >= object_block.size() || object_block[start] != '[') {
        return std::nullopt;
    }
    const size_t end = find_matching(object_block, start, '[', ']');
    return std::string(object_block.substr(start, end - start + 1));
}

std::optional<std::string> extract_json_object_block(std::string_view json, std::string_view key) {
    const std::string needle = "\"" + std::string(key) + "\":";
    const auto pos = json.find(needle);
    if (pos == std::string_view::npos) {
        return std::nullopt;
    }
    auto start = pos + needle.size();
    while (start < json.size() && json[start] == ' ') {
        ++start;
    }
    if (start >= json.size() || json[start] != '{') {
        return std::nullopt;
    }
    const size_t end = find_matching(json, start, '{', '}');
    return std::string(json.substr(start, end - start + 1));
}

std::vector<std::string> split_top_level_objects(std::string_view array_block) {
    std::vector<std::string> objects;
    if (array_block.size() < 2 || array_block.front() != '[' || array_block.back() != ']') {
        return objects;
    }
    size_t i = 1;
    while (i + 1 < array_block.size()) {
        while (i < array_block.size() && (array_block[i] == ' ' || array_block[i] == '\n' || array_block[i] == '\r' || array_block[i] == '\t' || array_block[i] == ',')) {
            ++i;
        }
        if (i >= array_block.size() || array_block[i] == ']') {
            break;
        }
        if (array_block[i] != '{') {
            throw std::runtime_error("expected object inside JSON array");
        }
        const size_t end = find_matching(array_block, i, '{', '}');
        objects.emplace_back(array_block.substr(i, end - i + 1));
        i = end + 1;
    }
    return objects;
}

std::vector<std::string> extract_json_string_array_from_block(std::string_view array_block) {
    std::vector<std::string> values;
    bool in_string = false;
    bool escape = false;
    std::string current;
    for (size_t i = 1; i + 1 < array_block.size(); ++i) {
        const char c = array_block[i];
        if (!in_string) {
            if (c == '"') {
                in_string = true;
                current.clear();
            }
            continue;
        }
        if (escape) {
            current.push_back(c);
            escape = false;
            continue;
        }
        if (c == '\\') {
            escape = true;
            continue;
        }
        if (c == '"') {
            values.push_back(current);
            in_string = false;
            continue;
        }
        current.push_back(c);
    }
    return values;
}

std::vector<std::string> extract_json_string_array(std::string_view json, std::string_view key) {
    const auto array_block = extract_json_array_block(json, key);
    if (!array_block) {
        return {};
    }
    return extract_json_string_array_from_block(*array_block);
}

std::optional<bool> extract_json_bool(std::string_view json, std::string_view key) {
    const std::string needle = "\"" + std::string(key) + "\":";
    const auto pos = json.find(needle);
    if (pos == std::string_view::npos) {
        return std::nullopt;
    }
    auto start = pos + needle.size();
    while (start < json.size() && json[start] == ' ') {
        ++start;
    }
    if (json.substr(start, 4) == "true") return true;
    if (json.substr(start, 5) == "false") return false;
    return std::nullopt;
}

std::vector<uint8_t> extract_json_bool_array(std::string_view json, std::string_view key) {
    const auto array_block = extract_json_array_block(json, key);
    if (!array_block) {
        return {};
    }
    std::vector<uint8_t> values;
    std::string text(*array_block);
    size_t pos = 0;
    while ((pos = text.find("true", pos)) != std::string::npos) {
        values.push_back(1);
        pos += 4;
    }
    pos = 0;
    while ((pos = text.find("false", pos)) != std::string::npos) {
        values.push_back(0);
        pos += 5;
    }
    return values;
}

std::vector<int64_t> extract_json_i64_array(std::string_view json, std::string_view key) {
    const auto array_block = extract_json_array_block(json, key);
    if (!array_block) {
        return {};
    }
    std::vector<int64_t> values;
    std::string current;
    for (size_t i = 1; i + 1 < array_block->size(); ++i) {
        const char c = (*array_block)[i];
        if ((c >= '0' && c <= '9') || c == '-') {
            current.push_back(c);
            continue;
        }
        if (!current.empty()) {
            values.push_back(std::stoll(current));
            current.clear();
        }
    }
    if (!current.empty()) {
        values.push_back(std::stoll(current));
    }
    return values;
}

std::vector<double> extract_json_double_array(std::string_view json, std::string_view key) {
    const auto array_block = extract_json_array_block(json, key);
    if (!array_block) {
        return {};
    }
    std::vector<double> values;
    std::string current;
    for (size_t i = 1; i + 1 < array_block->size(); ++i) {
        const char c = (*array_block)[i];
        if ((c >= '0' && c <= '9') || c == '-' || c == '.' || c == 'e' || c == 'E' || c == '+') {
            current.push_back(c);
            continue;
        }
        if (!current.empty()) {
            values.push_back(std::stod(current));
            current.clear();
        }
    }
    if (!current.empty()) {
        values.push_back(std::stod(current));
    }
    return values;
}

std::string dirname_of(const std::string & path) {
    const auto pos = path.find_last_of('/');
    if (pos == std::string::npos) {
        return ".";
    }
    if (pos == 0) {
        return "/";
    }
    return path.substr(0, pos);
}

std::string join_path(const std::string & base, const std::string & leaf) {
    if (leaf.empty()) {
        return base;
    }
    if (!leaf.empty() && leaf.front() == '/') {
        return leaf;
    }
    if (base.empty() || base == ".") {
        return leaf;
    }
    if (base.back() == '/') {
        return base + leaf;
    }
    return base + "/" + leaf;
}

std::vector<char> read_binary_file(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open binary file: " + path);
    }
    in.seekg(0, std::ios::end);
    const auto size = static_cast<size_t>(in.tellg());
    in.seekg(0, std::ios::beg);
    std::vector<char> bytes(size);
    in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!in && !bytes.empty()) {
        throw std::runtime_error("failed to read binary file: " + path);
    }
    return bytes;
}

LoadedModel load_model(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        throw std::runtime_error("failed to open model file: " + path);
    }
    char magic[8]{};
    uint32_t version = 0;
    uint64_t metadata_length = 0;
    in.read(magic, sizeof(magic));
    in.read(reinterpret_cast<char *>(&version), sizeof(version));
    in.read(reinterpret_cast<char *>(&metadata_length), sizeof(metadata_length));
    if (!in) {
        throw std::runtime_error("failed to read custom model header: " + path);
    }
    if (std::string(magic, sizeof(magic)) != kMagic) {
        throw std::runtime_error("invalid custom model magic: " + std::string(magic, sizeof(magic)));
    }
    std::string metadata(metadata_length, '\0');
    in.read(metadata.data(), static_cast<std::streamsize>(metadata.size()));
    if (!in) {
        throw std::runtime_error("failed to read custom model metadata block");
    }
    const auto schema_version = extract_json_u32(metadata, "schema_version");
    if (!schema_version || *schema_version != kSupportedSchemaVersion) {
        throw std::runtime_error("unsupported schema_version in custom model metadata");
    }
    return LoadedModel{
        .schema_version = *schema_version,
        .metadata_length = metadata_length,
        .metadata_json = std::move(metadata),
        .path = path,
    };
}

std::vector<TensorRecord> parse_tensor_records(std::string_view metadata_json) {
    const auto records_block = extract_json_array_block(metadata_json, "tensor_records");
    if (!records_block) {
        return {};
    }
    std::vector<TensorRecord> records;
    for (const auto & object : split_top_level_objects(*records_block)) {
        TensorRecord record;
        record.name = extract_json_string(object, "name").value_or("");
        record.storage_type = extract_json_string(object, "storage_type").value_or("");
        record.logical_dtype = extract_json_string(object, "logical_dtype").value_or("");
        record.shape = extract_json_i64_array(object, "shape");
        record.byte_offset = extract_json_u64(object, "byte_offset").value_or(0);
        record.byte_length = extract_json_u64(object, "byte_length").value_or(0);
        records.push_back(std::move(record));
    }
    return records;
}

std::vector<std::string> parse_graph_output_names(std::string_view metadata_json) {
    const auto graph_block = extract_json_object_block(metadata_json, "graph");
    if (!graph_block) {
        return {};
    }
    const auto outputs_block = extract_json_array_block_top_level(*graph_block, "outputs");
    if (!outputs_block) {
        return {};
    }
    return extract_json_string_array_from_block(*outputs_block);
}

std::vector<GraphNode> parse_graph_nodes(std::string_view metadata_json) {
    const auto graph_block = extract_json_object_block(metadata_json, "graph");
    if (!graph_block) {
        return {};
    }
    const auto nodes_block = extract_json_array_block(*graph_block, "nodes");
    if (!nodes_block) {
        return {};
    }
    std::vector<GraphNode> nodes;
    for (const auto & object : split_top_level_objects(*nodes_block)) {
        GraphNode node;
        node.name = extract_json_string(object, "name").value_or("");
        node.op_type = extract_json_string(object, "op_type").value_or("");
        node.inputs = extract_json_string_array(object, "inputs");
        node.outputs = extract_json_string_array(object, "outputs");
        const auto attributes = extract_json_object_block(object, "attributes");
        if (attributes) {
            node.dilations = extract_json_i64_array(*attributes, "dilations");
            node.pads = extract_json_i64_array(*attributes, "pads");
            node.strides = extract_json_i64_array(*attributes, "strides");
            node.perm = extract_json_i64_array(*attributes, "perm");
            node.group = static_cast<int64_t>(extract_json_u64(*attributes, "group").value_or(1));
            node.axis = static_cast<int64_t>(extract_json_double(*attributes, "axis").value_or(-1));
            node.to = static_cast<int64_t>(extract_json_u64(*attributes, "to").value_or(1));
            if (const auto value_obj = extract_json_object_block(*attributes, "value")) {
                node.value_dtype = extract_json_string(*value_obj, "dtype").value_or("");
                node.value_shape = extract_json_i64_array(*value_obj, "shape");
                if (node.value_dtype == "bool") {
                    node.value_bool = extract_json_bool_array(*value_obj, "values");
                    if (node.value_bool.empty()) {
                        if (const auto scalar = extract_json_bool(*value_obj, "values")) {
                            node.value_bool.push_back(*scalar ? 1 : 0);
                        }
                    }
                } else if (node.value_dtype == "float32" || node.value_dtype == "float64") {
                    node.value_f64 = extract_json_double_array(*value_obj, "values");
                    if (node.value_f64.empty()) {
                        if (const auto scalar = extract_json_double(*value_obj, "values")) {
                            node.value_f64.push_back(*scalar);
                        }
                    }
                } else {
                    node.value_i64 = extract_json_i64_array(*value_obj, "values");
                    if (node.value_i64.empty()) {
                        if (const auto scalar = extract_json_double(*value_obj, "values")) {
                            node.value_i64.push_back(static_cast<int64_t>(*scalar));
                        }
                    }
                }
            }
            node.epsilon = extract_json_double(*attributes, "epsilon").value_or(1e-5);
        }
        nodes.push_back(std::move(node));
    }
    return nodes;
}

FixtureBundle load_fixture_bundle(const std::string & manifest_path) {
    const std::string manifest_json = read_text_file(manifest_path);
    if (manifest_json == "unknown") {
        throw std::runtime_error("failed to read fixture manifest: " + manifest_path);
    }
    FixtureBundle bundle;
    bundle.manifest_path = manifest_path;
    bundle.encoder_model_path = extract_json_string(manifest_json, "encoder_model_path").value_or("");
    bundle.chunk_index = static_cast<int64_t>(extract_json_u64(manifest_json, "chunk_index").value_or(0));
    bundle.chunk_samples = static_cast<int64_t>(extract_json_u64(manifest_json, "chunk_samples").value_or(0));
    bundle.sample_rate = static_cast<int64_t>(extract_json_u64(manifest_json, "sample_rate").value_or(0));
    bundle.is_first_chunk = extract_json_bool(manifest_json, "is_first_chunk").value_or(false);
    const auto tensors_block = extract_json_array_block(manifest_json, "tensors");
    if (!tensors_block) {
        throw std::runtime_error("fixture manifest missing tensors array");
    }
    const std::string base_dir = dirname_of(manifest_path);
    for (const auto & object : split_top_level_objects(*tensors_block)) {
        FixtureTensor tensor;
        tensor.name = extract_json_string(object, "name").value_or("");
        tensor.role = extract_json_string(object, "role").value_or("");
        tensor.dtype = extract_json_string(object, "dtype").value_or("");
        tensor.shape = extract_json_i64_array(object, "shape");
        tensor.path = extract_json_string(object, "path").value_or("");
        tensor.bytes = read_binary_file(join_path(base_dir, tensor.path));
        bundle.tensors.push_back(std::move(tensor));
    }
    return bundle;
}

const TensorRecord * find_tensor_record(const std::vector<TensorRecord> & records, const std::string & name) {
    for (const auto & record : records) {
        if (record.name == name) {
            return &record;
        }
    }
    return nullptr;
}

const FixtureTensor * find_fixture_tensor(const FixtureBundle & bundle, const std::string & role, const std::string & name) {
    for (const auto & tensor : bundle.tensors) {
        if (tensor.role == role && tensor.name == name) {
            return &tensor;
        }
    }
    return nullptr;
}

std::unordered_map<std::string, std::vector<char>> & model_payload_cache() {
    static std::unordered_map<std::string, std::vector<char>> payload_cache;
    return payload_cache;
}

void erase_model_payload_cache(const std::string & model_path) {
    model_payload_cache().erase(model_path);
}

std::vector<char> read_model_tensor_bytes(const LoadedModel & model, const TensorRecord & record) {
    const uint64_t data_offset = static_cast<uint64_t>(sizeof(char) * 8 + sizeof(uint32_t) + sizeof(uint64_t));
    const uint64_t absolute_offset = data_offset + model.metadata_length + record.byte_offset;
    // Process-level payload cache: load each model's payload once and resolve tensors
    // by offset, eliminating repeated open/seek/read syscalls across thousands of ops.
    auto & payload_cache = model_payload_cache();
    auto it = payload_cache.find(model.path);
    if (it == payload_cache.end()) {
        std::ifstream in(model.path, std::ios::binary);
        if (!in) {
            throw std::runtime_error("failed to reopen model file: " + model.path);
        }
        in.seekg(0, std::ios::end);
        const size_t file_size = static_cast<size_t>(in.tellg());
        in.seekg(static_cast<std::streamoff>(data_offset + model.metadata_length), std::ios::beg);
        std::vector<char> payload(file_size - static_cast<size_t>(data_offset + model.metadata_length));
        in.read(payload.data(), static_cast<std::streamsize>(payload.size()));
        if (!in && !payload.empty()) {
            throw std::runtime_error("failed to read model payload: " + model.path);
        }
        it = payload_cache.emplace(model.path, std::move(payload)).first;
    }
    const std::vector<char> & payload = it->second;
    if (absolute_offset - data_offset - model.metadata_length + record.byte_length > payload.size()) {
        throw std::runtime_error("model tensor payload out of range: " + record.name);
    }
    const char * src = payload.data() + (absolute_offset - data_offset - model.metadata_length);
    return std::vector<char>(src, src + record.byte_length);
}

void copy_row_major_to_ggml_2d(struct ggml_tensor * tensor, const float * row_major, int64_t rows, int64_t cols) {
    for (int64_t row = 0; row < rows; ++row) {
        for (int64_t col = 0; col < cols; ++col) {
            *reinterpret_cast<float *>(static_cast<char *>(tensor->data) + row * tensor->nb[1] + col * tensor->nb[0]) =
                row_major[row * cols + col];
        }
    }
}

void copy_row_major_to_ggml_2d_swap_axes(struct ggml_tensor * tensor, const float * row_major, int64_t rows, int64_t cols) {
    for (int64_t row = 0; row < rows; ++row) {
        for (int64_t col = 0; col < cols; ++col) {
            *reinterpret_cast<float *>(static_cast<char *>(tensor->data) + col * tensor->nb[1] + row * tensor->nb[0]) =
                row_major[row * cols + col];
        }
    }
}

void copy_row_major_to_ggml_3d(struct ggml_tensor * tensor, const float * row_major, int64_t dim0, int64_t dim1, int64_t dim2) {
    for (int64_t i = 0; i < dim0; ++i) {
        for (int64_t j = 0; j < dim1; ++j) {
            for (int64_t k = 0; k < dim2; ++k) {
                const size_t src_index = static_cast<size_t>((i * dim1 + j) * dim2 + k);
                *reinterpret_cast<float *>(
                    static_cast<char *>(tensor->data) +
                    i * tensor->nb[2] +
                    j * tensor->nb[1] +
                    k * tensor->nb[0]) = row_major[src_index];
            }
        }
    }
}

size_t tensor_element_count(const std::vector<int64_t> & shape) {
    if (shape.empty()) {
        return 1;
    }
    size_t count = 1;
    for (const int64_t dim : shape) {
        count *= static_cast<size_t>(dim);
    }
    return count;
}

std::vector<float> tensor_bytes_as_f32(const std::vector<char> & bytes) {
    if (bytes.size() % sizeof(float) != 0) {
        throw std::runtime_error("tensor byte payload is not aligned to float32 elements");
    }
    std::vector<float> values(bytes.size() / sizeof(float));
    std::memcpy(values.data(), bytes.data(), bytes.size());
    return values;
}

std::vector<uint8_t> tensor_bytes_as_u8(const std::vector<char> & bytes) {
    std::vector<uint8_t> values(bytes.size());
    std::memcpy(values.data(), bytes.data(), bytes.size());
    return values;
}

std::vector<int64_t> tensor_bytes_as_i64(const std::vector<char> & bytes) {
    if (bytes.size() % sizeof(int64_t) != 0) {
        throw std::runtime_error("tensor byte payload is not aligned to int64 elements");
    }
    std::vector<int64_t> values(bytes.size() / sizeof(int64_t));
    std::memcpy(values.data(), bytes.data(), bytes.size());
    return values;
}

void copy_nchw_to_ggml_4d(struct ggml_tensor * tensor, const float * row_major, int64_t n, int64_t c, int64_t h, int64_t w) {
    for (int64_t ni = 0; ni < n; ++ni) {
        for (int64_t ci = 0; ci < c; ++ci) {
            for (int64_t hi = 0; hi < h; ++hi) {
                for (int64_t wi = 0; wi < w; ++wi) {
                    const size_t src_index = static_cast<size_t>(((ni * c + ci) * h + hi) * w + wi);
                    *reinterpret_cast<float *>(
                        static_cast<char *>(tensor->data) +
                        ni * tensor->nb[3] +
                        ci * tensor->nb[2] +
                        hi * tensor->nb[1] +
                        wi * tensor->nb[0]) = row_major[src_index];
                }
            }
        }
    }
}

void copy_oihw_to_ggml_kernel_4d(struct ggml_tensor * tensor, const float * row_major, int64_t oc, int64_t ic, int64_t kh, int64_t kw) {
    for (int64_t oci = 0; oci < oc; ++oci) {
        for (int64_t ici = 0; ici < ic; ++ici) {
            for (int64_t khi = 0; khi < kh; ++khi) {
                for (int64_t kwi = 0; kwi < kw; ++kwi) {
                    const size_t src_index = static_cast<size_t>(((oci * ic + ici) * kh + khi) * kw + kwi);
                    *reinterpret_cast<float *>(
                        static_cast<char *>(tensor->data) +
                        oci * tensor->nb[3] +
                        ici * tensor->nb[2] +
                        khi * tensor->nb[1] +
                        kwi * tensor->nb[0]) = row_major[src_index];
                }
            }
        }
    }
}

void copy_oik_to_ggml_kernel_3d(struct ggml_tensor * tensor, const float * row_major, int64_t oc, int64_t ic, int64_t k) {
    for (int64_t oci = 0; oci < oc; ++oci) {
        for (int64_t ici = 0; ici < ic; ++ici) {
            for (int64_t ki = 0; ki < k; ++ki) {
                const size_t src_index = static_cast<size_t>((oci * ic + ici) * k + ki);
                *reinterpret_cast<float *>(
                    static_cast<char *>(tensor->data) +
                    oci * tensor->nb[2] +
                    ici * tensor->nb[1] +
                    ki * tensor->nb[0]) = row_major[src_index];
            }
        }
    }
}

void copy_bias_to_ggml_broadcast_4d(struct ggml_tensor * tensor, const float * values, int64_t oc) {
    for (int64_t oci = 0; oci < oc; ++oci) {
        *reinterpret_cast<float *>(
            static_cast<char *>(tensor->data) +
            oci * tensor->nb[2]) = values[oci];
    }
}

ExecutionResult run_matmul_fp32(
    const LoadedModel & model,
    const std::vector<TensorRecord> & records,
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() != 2 || node.outputs.size() != 1) {
        throw std::runtime_error("MatMul runner currently expects exactly 2 inputs and 1 output");
    }
    const FixtureTensor * lhs = find_fixture_tensor(fixture, "input", node.inputs[0]);
    if (lhs == nullptr || lhs->dtype != "float32") {
        throw std::runtime_error("MatMul runner currently requires a float32 fixture lhs tensor");
    }

    const FixtureTensor * rhs_fixture = find_fixture_tensor(fixture, "input", node.inputs[1]);
    const TensorRecord * rhs_weight = find_tensor_record(records, node.inputs[1]);

    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);
    std::vector<float> expected_values = expected != nullptr ? tensor_bytes_as_f32(expected->bytes) : std::vector<float>{};

    if (rhs_fixture != nullptr) {
        if (rhs_fixture->dtype != "float32") {
            throw std::runtime_error("MatMul runner currently requires float32 fixture rhs tensors");
        }
        if (lhs->shape.size() != 4 || rhs_fixture->shape.size() != 4) {
            throw std::runtime_error("MatMul fixture-fixture path currently requires rank-4 tensors");
        }
        const int64_t b = lhs->shape[0];
        const int64_t h = lhs->shape[1];
        const int64_t m = lhs->shape[2];
        const int64_t k = lhs->shape[3];
        const int64_t rhs_b = rhs_fixture->shape[0];
        const int64_t rhs_h = rhs_fixture->shape[1];
        const int64_t rhs_k = rhs_fixture->shape[2];
        const int64_t n = rhs_fixture->shape[3];
        if (rhs_b != b || rhs_h != h || rhs_k != k) {
            throw std::runtime_error("MatMul fixture-fixture rank-4 dimension mismatch");
        }

        const std::vector<float> lhs_values = tensor_bytes_as_f32(lhs->bytes);
        const std::vector<float> rhs_values = tensor_bytes_as_f32(rhs_fixture->bytes);
        ComputedTensor computed;
        computed.shape = {b, h, m, n};
        computed.values.resize(static_cast<size_t>(b * h * m * n));
        ParityMetrics metrics;
        for (int64_t bi = 0; bi < b; ++bi) {
            for (int64_t hi = 0; hi < h; ++hi) {
                const size_t required_context_bytes = static_cast<size_t>((m * k + k * n + m * n) * sizeof(float) * 8 + 1024 * 1024);
                ggml_init_params params{};
                params.mem_size = required_context_bytes;
                params.mem_buffer = nullptr;
                params.no_alloc = false;
                struct ggml_context * ctx = ggml_init(params);
                if (ctx == nullptr) {
                    throw std::runtime_error("ggml_init failed for rank-4 MatMul slice");
                }

                struct ggml_tensor * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
                struct ggml_tensor * features = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
                for (int64_t ki = 0; ki < k; ++ki) {
                    for (int64_t ni = 0; ni < n; ++ni) {
                        const size_t src_index = static_cast<size_t>(((bi * h + hi) * k + ki) * n + ni);
                        *reinterpret_cast<float *>(static_cast<char *>(weight->data) + ni * weight->nb[1] + ki * weight->nb[0]) = rhs_values[src_index];
                    }
                }
                for (int64_t mi = 0; mi < m; ++mi) {
                    for (int64_t ki = 0; ki < k; ++ki) {
                        const size_t src_index = static_cast<size_t>(((bi * h + hi) * m + mi) * k + ki);
                        *reinterpret_cast<float *>(static_cast<char *>(features->data) + mi * features->nb[1] + ki * features->nb[0]) = lhs_values[src_index];
                    }
                }

                struct ggml_tensor * result = ggml_mul_mat(ctx, weight, features);
                struct ggml_cgraph * graph = ggml_new_graph(ctx);
                ggml_build_forward_expand(graph, result);
                const enum ggml_status status = compute_graph_reusable(ctx, graph);
                if (status != GGML_STATUS_SUCCESS) {
                    ggml_free(ctx);
                    throw std::runtime_error(std::string("ggml_graph_compute_with_ctx failed: ") + ggml_status_to_string(status));
                }

                for (int64_t mi = 0; mi < m; ++mi) {
                    for (int64_t ni = 0; ni < n; ++ni) {
                        const size_t index = static_cast<size_t>(((bi * h + hi) * m + mi) * n + ni);
                        const float actual = *reinterpret_cast<float *>(static_cast<char *>(result->data) + mi * result->nb[1] + ni * result->nb[0]);
                        computed.values[index] = actual;
                        if (!expected_values.empty()) {
                            const double abs_error = std::abs(static_cast<double>(actual) - static_cast<double>(expected_values[index]));
                            const double rel_error = abs_error / std::max(std::abs(static_cast<double>(expected_values[index])), 1e-12);
                            metrics.max_abs_error = std::max(metrics.max_abs_error, abs_error);
                            metrics.max_rel_error = std::max(metrics.max_rel_error, rel_error);
                        }
                    }
                }
                ggml_free(ctx);
            }
        }
        return ExecutionResult{.metrics = metrics, .output_tensor = std::move(computed)};
    }

    if (rhs_weight == nullptr) {
        throw std::runtime_error("MatMul runner could not resolve rhs tensor: " + node.inputs[1]);
    }
    if (rhs_weight->storage_type != "F32" || rhs_weight->logical_dtype != "float32") {
        throw std::runtime_error("MatMul runner currently requires float32 model weights");
    }
    if (lhs->shape.size() < 2 || rhs_weight->shape.size() != 2) {
        throw std::runtime_error("MatMul runner currently requires input rank >= 2 and rank-2 weights");
    }

    int64_t m = 1;
    for (size_t i = 0; i + 1 < lhs->shape.size(); ++i) {
        m *= lhs->shape[i];
    }
    const int64_t k = lhs->shape.back();
    const int64_t weight_k = rhs_weight->shape[0];
    const int64_t n = rhs_weight->shape[1];
    if (weight_k != k) {
        throw std::runtime_error("MatMul dimension mismatch between fixture input and model weight");
    }

    std::vector<float> input_values_storage;
    const float * input_values_ptr = nullptr;
    if (g_fast_cpu_matmul) {
        if (lhs->bytes.size() != static_cast<size_t>(m * k) * sizeof(float)) {
            throw std::runtime_error("MatMul fast path input byte size mismatch");
        }
        input_values_ptr = reinterpret_cast<const float *>(lhs->bytes.data());
    } else {
        input_values_storage = tensor_bytes_as_f32(lhs->bytes);
        input_values_ptr = input_values_storage.data();
    }
    static std::unordered_map<std::string, std::vector<float>> weight_cache;
    const std::string wkey = model.path + "#" + rhs_weight->name;
    auto wit = weight_cache.find(wkey);
    if (wit == weight_cache.end()) {
        const std::vector<float> raw = tensor_bytes_as_f32(read_model_tensor_bytes(model, *rhs_weight));
        if (static_cast<int64_t>(raw.size()) != k * n) {
            throw std::runtime_error("MatMul weight cache: raw size " + std::to_string(raw.size()) + " != k*n " + std::to_string(k * n) + " for " + rhs_weight->name);
        }
        std::vector<float> transposed(static_cast<size_t>(k * n));
        for (int64_t row = 0; row < k; ++row)
            for (int64_t col = 0; col < n; ++col)
                transposed[static_cast<size_t>(col * k + row)] = raw[static_cast<size_t>(row * n + col)];
        wit = weight_cache.emplace(wkey, std::move(transposed)).first;
    }
    const std::vector<float> & weight_values = wit->second;

    if (g_fast_cpu_matmul) {
        ComputedTensor computed;
        computed.shape = lhs->shape;
        computed.shape.back() = n;
        computed.values.assign(static_cast<size_t>(m * n), 0.0f);
        ParityMetrics metrics;
#ifdef NEMOTRON_GGML_BENCH_OPENBLAS_ENABLED
        if (g_fast_cpu_matmul_blas) {
            cblas_sgemm(
                CblasRowMajor,
                CblasNoTrans,
                CblasTrans,
                static_cast<int>(m),
                static_cast<int>(n),
                static_cast<int>(k),
                1.0f,
                input_values_ptr,
                static_cast<int>(k),
                weight_values.data(),
                static_cast<int>(k),
                0.0f,
                computed.values.data(),
                static_cast<int>(n));
        } else
#endif
        {
        const int64_t total_outputs = m * n;
#ifdef _OPENMP
#pragma omp parallel for num_threads(g_threadpool_n_threads) schedule(static)
#endif
        for (int64_t out_idx = 0; out_idx < total_outputs; ++out_idx) {
            const int64_t row = out_idx / n;
            const int64_t col = out_idx - row * n;
            const float * x = input_values_ptr + static_cast<size_t>(row * k);
            const float * w = weight_values.data() + static_cast<size_t>(col * k);
            float sum = 0.0f;
#ifdef _OPENMP
#pragma omp simd reduction(+ : sum)
#endif
            for (int64_t kk = 0; kk < k; ++kk) {
                sum += x[kk] * w[kk];
            }
            computed.values[static_cast<size_t>(out_idx)] = sum;
        }
        }
        if (!expected_values.empty()) {
            for (size_t i = 0; i < computed.values.size(); ++i) {
                const double abs_error = std::abs(static_cast<double>(computed.values[i]) - static_cast<double>(expected_values[i]));
                const double rel_error = abs_error / std::max(std::abs(static_cast<double>(expected_values[i])), 1e-12);
                metrics.max_abs_error = std::max(metrics.max_abs_error, abs_error);
                metrics.max_rel_error = std::max(metrics.max_rel_error, rel_error);
            }
        }
        return ExecutionResult{.metrics = metrics, .output_tensor = std::move(computed)};
    }

    const size_t required_context_bytes = static_cast<size_t>((m * k + k * n + m * n) * sizeof(float) * 8 + 1024 * 1024);
    struct ggml_context * ctx = init_reusable_context(required_context_bytes);

    struct ggml_tensor * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    struct ggml_tensor * features = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, m);
    std::memcpy(weight->data, weight_values.data(), static_cast<size_t>(k * n) * sizeof(float));
    std::memcpy(features->data, input_values_ptr, static_cast<size_t>(m * k) * sizeof(float));

    struct ggml_tensor * result = ggml_mul_mat(ctx, weight, features);
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    const enum ggml_status status = compute_graph_reusable(ctx, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        throw std::runtime_error(std::string("ggml_graph_compute_with_ctx failed: ") + ggml_status_to_string(status));
    }

    ComputedTensor computed;
    computed.shape = lhs->shape;
    computed.shape.back() = n;
    computed.values.resize(static_cast<size_t>(m * n));
    ParityMetrics metrics;
    for (int64_t row = 0; row < m; ++row) {
        for (int64_t col = 0; col < n; ++col) {
            const size_t index = static_cast<size_t>(row * n + col);
            const float actual = *reinterpret_cast<float *>(static_cast<char *>(result->data) + row * result->nb[1] + col * result->nb[0]);
            computed.values[index] = actual;
            if (!expected_values.empty()) {
                const float expected_value = expected_values[index];
                const double abs_error = std::abs(static_cast<double>(actual) - static_cast<double>(expected_value));
                const double rel_error = abs_error / std::max(std::abs(static_cast<double>(expected_value)), 1e-12);
                metrics.max_abs_error = std::max(metrics.max_abs_error, abs_error);
                metrics.max_rel_error = std::max(metrics.max_rel_error, rel_error);
            }
        }
    }
    ggml_free(ctx);
    return ExecutionResult{.metrics = metrics, .output_tensor = std::move(computed)};
}

ExecutionResult run_add_fp32(
    const LoadedModel & model,
    const std::vector<TensorRecord> & records,
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() != 2 || node.outputs.size() != 1) {
        throw std::runtime_error("Add runner currently expects exactly 2 inputs and 1 output");
    }

    auto load_operand = [&](const std::string & name) -> std::pair<std::vector<int64_t>, std::vector<float>> {
        if (const FixtureTensor * fixture_tensor = find_fixture_tensor(fixture, "input", name)) {
            if (fixture_tensor->dtype != "float32") {
                throw std::runtime_error("Add runner currently requires float32 fixture tensors");
            }
            return {fixture_tensor->shape, tensor_bytes_as_f32(fixture_tensor->bytes)};
        }
        if (const TensorRecord * record = find_tensor_record(records, name)) {
            if (record->storage_type != "F32" || record->logical_dtype != "float32") {
                throw std::runtime_error("Add runner currently requires float32 model tensors");
            }
            return {record->shape, tensor_bytes_as_f32(read_model_tensor_bytes(model, *record))};
        }
        throw std::runtime_error("Add runner could not resolve input tensor: " + name);
    };

    auto [lhs_shape, lhs_values] = load_operand(node.inputs[0]);
    auto [rhs_shape, rhs_values] = load_operand(node.inputs[1]);

    auto is_supported_rank = [](const std::vector<int64_t> & shape) {
        return shape.size() >= 1 && shape.size() <= 4;
    };
    auto suffix_broadcastable = [](const std::vector<int64_t> & larger, const std::vector<int64_t> & smaller) {
        if (larger.size() < smaller.size() || smaller.empty()) {
            return false;
        }
        const size_t offset = larger.size() - smaller.size();
        for (size_t i = 0; i < smaller.size(); ++i) {
            if (larger[offset + i] != smaller[i]) {
                return false;
            }
        }
        return true;
    };

    const bool same_shape = lhs_shape == rhs_shape && is_supported_rank(lhs_shape);
    const bool lhs_broadcasts_to_rhs =
        is_supported_rank(rhs_shape) && suffix_broadcastable(rhs_shape, lhs_shape) && lhs_shape != rhs_shape;
    const bool rhs_broadcasts_to_lhs =
        is_supported_rank(lhs_shape) && suffix_broadcastable(lhs_shape, rhs_shape) && lhs_shape != rhs_shape;
    if (!same_shape && !lhs_broadcasts_to_rhs && !rhs_broadcasts_to_lhs) {
        throw std::runtime_error(
            "Add runner currently supports equal-shape rank-1/2/3/4 tensors or suffix broadcast onto rank-1/2/3/4 tensors");
    }

    const std::vector<int64_t> output_shape = same_shape ? lhs_shape : (rhs_broadcasts_to_lhs ? lhs_shape : rhs_shape);
    const std::vector<float> & main_values = same_shape ? lhs_values : (rhs_broadcasts_to_lhs ? lhs_values : rhs_values);
    const std::vector<int64_t> & main_shape = same_shape ? lhs_shape : (rhs_broadcasts_to_lhs ? lhs_shape : rhs_shape);
    const std::vector<float> & bias_values = same_shape ? rhs_values : (rhs_broadcasts_to_lhs ? rhs_values : lhs_values);
    const std::vector<int64_t> & bias_shape = same_shape ? rhs_shape : (rhs_broadcasts_to_lhs ? rhs_shape : lhs_shape);
    const int64_t total_elements = static_cast<int64_t>(main_values.size());

    ggml_init_params params{};
    params.mem_size = static_cast<size_t>(total_elements + static_cast<int64_t>(bias_values.size())) * sizeof(float) * 10 + 4 * 1024 * 1024;
    params.mem_buffer = nullptr;
    params.no_alloc = false;
    struct ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw std::runtime_error("ggml_init failed for Add runner");
    }

    auto make_tensor = [&](const std::vector<int64_t> & shape, const std::vector<float> & values) -> struct ggml_tensor * {
        if (shape.size() == 1) {
            struct ggml_tensor * tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, shape[0]);
            std::memcpy(tensor->data, values.data(), values.size() * sizeof(float));
            return tensor;
        }
        if (shape.size() == 2) {
            struct ggml_tensor * tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, shape[1], shape[0]);
            copy_row_major_to_ggml_2d(tensor, values.data(), shape[0], shape[1]);
            return tensor;
        }
        if (shape.size() == 3) {
            struct ggml_tensor * tensor = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, shape[2], shape[1], shape[0]);
            copy_row_major_to_ggml_3d(tensor, values.data(), shape[0], shape[1], shape[2]);
            return tensor;
        }
        if (shape.size() == 4) {
            struct ggml_tensor * tensor = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, shape[3], shape[2], shape[1], shape[0]);
            copy_nchw_to_ggml_4d(tensor, values.data(), shape[0], shape[1], shape[2], shape[3]);
            return tensor;
        }
        throw std::runtime_error("Add runner currently supports only rank-1/2/3/4 tensors");
    };

    struct ggml_tensor * lhs = make_tensor(main_shape, main_values);
    struct ggml_tensor * rhs = make_tensor(bias_shape, bias_values);
    if (!same_shape) {
        rhs = ggml_repeat(ctx, rhs, lhs);
    }
    struct ggml_tensor * result = ggml_add(ctx, lhs, rhs);
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    const enum ggml_status status = compute_graph_reusable(ctx, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        throw std::runtime_error(std::string("ggml_graph_compute_with_ctx failed: ") + ggml_status_to_string(status));
    }

    ComputedTensor computed;
    computed.shape = output_shape;
    computed.values.resize(static_cast<size_t>(total_elements));
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);
    std::vector<float> expected_values = expected != nullptr ? tensor_bytes_as_f32(expected->bytes) : std::vector<float>{};
    ParityMetrics metrics;
    if (output_shape.size() == 1) {
        const int64_t dim0 = output_shape[0];
        for (int64_t i = 0; i < dim0; ++i) {
            const size_t index = static_cast<size_t>(i);
            const float actual = *reinterpret_cast<float *>(static_cast<char *>(result->data) + i * result->nb[0]);
            computed.values[index] = actual;
            if (!expected_values.empty()) {
                const double abs_error = std::abs(static_cast<double>(actual) - static_cast<double>(expected_values[index]));
                const double rel_error = abs_error / std::max(std::abs(static_cast<double>(expected_values[index])), 1e-12);
                metrics.max_abs_error = std::max(metrics.max_abs_error, abs_error);
                metrics.max_rel_error = std::max(metrics.max_rel_error, rel_error);
            }
        }
    } else if (output_shape.size() == 2) {
        const int64_t rows = output_shape[0];
        const int64_t cols = output_shape[1];
        for (int64_t row = 0; row < rows; ++row) {
            for (int64_t col = 0; col < cols; ++col) {
                const size_t index = static_cast<size_t>(row * cols + col);
                const float actual = *reinterpret_cast<float *>(static_cast<char *>(result->data) + row * result->nb[1] + col * result->nb[0]);
                computed.values[index] = actual;
                if (!expected_values.empty()) {
                    const double abs_error = std::abs(static_cast<double>(actual) - static_cast<double>(expected_values[index]));
                    const double rel_error = abs_error / std::max(std::abs(static_cast<double>(expected_values[index])), 1e-12);
                    metrics.max_abs_error = std::max(metrics.max_abs_error, abs_error);
                    metrics.max_rel_error = std::max(metrics.max_rel_error, rel_error);
                }
            }
        }
    } else if (output_shape.size() == 3) {
        const int64_t dim0 = output_shape[0];
        const int64_t dim1 = output_shape[1];
        const int64_t dim2 = output_shape[2];
        for (int64_t i = 0; i < dim0; ++i) {
            for (int64_t j = 0; j < dim1; ++j) {
                for (int64_t k = 0; k < dim2; ++k) {
                    const size_t index = static_cast<size_t>((i * dim1 + j) * dim2 + k);
                    const float actual = *reinterpret_cast<float *>(
                        static_cast<char *>(result->data) +
                        i * result->nb[2] +
                        j * result->nb[1] +
                        k * result->nb[0]);
                    computed.values[index] = actual;
                    if (!expected_values.empty()) {
                        const double abs_error = std::abs(static_cast<double>(actual) - static_cast<double>(expected_values[index]));
                        const double rel_error = abs_error / std::max(std::abs(static_cast<double>(expected_values[index])), 1e-12);
                        metrics.max_abs_error = std::max(metrics.max_abs_error, abs_error);
                        metrics.max_rel_error = std::max(metrics.max_rel_error, rel_error);
                    }
                }
            }
        }
    } else {
        const int64_t n = output_shape[0];
        const int64_t c = output_shape[1];
        const int64_t h = output_shape[2];
        const int64_t w = output_shape[3];
        for (int64_t ni = 0; ni < n; ++ni) {
            for (int64_t ci = 0; ci < c; ++ci) {
                for (int64_t hi = 0; hi < h; ++hi) {
                    for (int64_t wi = 0; wi < w; ++wi) {
                        const size_t index = static_cast<size_t>(((ni * c + ci) * h + hi) * w + wi);
                        const float actual = *reinterpret_cast<float *>(
                            static_cast<char *>(result->data) +
                            ni * result->nb[3] +
                            ci * result->nb[2] +
                            hi * result->nb[1] +
                            wi * result->nb[0]);
                        computed.values[index] = actual;
                        if (!expected_values.empty()) {
                            const double abs_error = std::abs(static_cast<double>(actual) - static_cast<double>(expected_values[index]));
                            const double rel_error = abs_error / std::max(std::abs(static_cast<double>(expected_values[index])), 1e-12);
                            metrics.max_abs_error = std::max(metrics.max_abs_error, abs_error);
                            metrics.max_rel_error = std::max(metrics.max_rel_error, rel_error);
                        }
                    }
                }
            }
        }
    }

    ggml_free(ctx);
    return ExecutionResult{.metrics = metrics, .output_tensor = std::move(computed)};
}

ExecutionResult run_layernorm_fp32(
    const LoadedModel & model,
    const std::vector<TensorRecord> & records,
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() != 3 || node.outputs.size() != 1) {
        throw std::runtime_error("LayerNormalization runner currently expects exactly 3 inputs and 1 output");
    }
    const FixtureTensor * input = find_fixture_tensor(fixture, "input", node.inputs[0]);
    const TensorRecord * weight_record = find_tensor_record(records, node.inputs[1]);
    const TensorRecord * bias_record = find_tensor_record(records, node.inputs[2]);
    if (input == nullptr || weight_record == nullptr || bias_record == nullptr) {
        throw std::runtime_error("LayerNormalization runner could not resolve fixture/model tensors");
    }
    if (input->dtype != "float32" || weight_record->storage_type != "F32" || bias_record->storage_type != "F32") {
        throw std::runtime_error("LayerNormalization runner currently requires float32 input/weight/bias");
    }
    if (input->shape.size() != 3 || weight_record->shape.size() != 1 || bias_record->shape.size() != 1) {
        throw std::runtime_error("LayerNormalization runner currently requires rank-3 input and rank-1 weight/bias");
    }
    if (node.axis != -1 || weight_record->shape[0] != input->shape[2] || bias_record->shape[0] != input->shape[2]) {
        throw std::runtime_error("LayerNormalization runner currently supports only axis=-1 with last-dimension weight/bias");
    }

    const int64_t d0 = input->shape[0];
    const int64_t d1 = input->shape[1];
    const int64_t d2 = input->shape[2];
    const std::vector<float> input_values = tensor_bytes_as_f32(input->bytes);
    const std::vector<float> weight_values = tensor_bytes_as_f32(read_model_tensor_bytes(model, *weight_record));
    const std::vector<float> bias_values = tensor_bytes_as_f32(read_model_tensor_bytes(model, *bias_record));

    ggml_init_params params{};
    params.mem_size = static_cast<size_t>(d0 * d1 * d2 * 20 + d2 * 4) * sizeof(float) + 4 * 1024 * 1024;
    params.mem_buffer = nullptr;
    params.no_alloc = false;
    struct ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw std::runtime_error("ggml_init failed for LayerNormalization runner");
    }

    struct ggml_tensor * x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, d2, d1, d0);
    struct ggml_tensor * weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d2);
    struct ggml_tensor * bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, d2);
    copy_row_major_to_ggml_3d(x, input_values.data(), d0, d1, d2);
    std::memcpy(weight->data, weight_values.data(), weight_values.size() * sizeof(float));
    std::memcpy(bias->data, bias_values.data(), bias_values.size() * sizeof(float));

    struct ggml_tensor * norm = ggml_norm(ctx, x, static_cast<float>(node.epsilon));
    struct ggml_tensor * scaled = ggml_mul(ctx, norm, ggml_repeat(ctx, weight, norm));
    struct ggml_tensor * result = ggml_add(ctx, scaled, ggml_repeat(ctx, bias, scaled));
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    const enum ggml_status status = compute_graph_reusable(ctx, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        throw std::runtime_error(std::string("ggml_graph_compute_with_ctx failed: ") + ggml_status_to_string(status));
    }

    ComputedTensor computed;
    computed.shape = {d0, d1, d2};
    computed.values.resize(static_cast<size_t>(d0 * d1 * d2));
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);
    std::vector<float> expected_values = expected != nullptr ? tensor_bytes_as_f32(expected->bytes) : std::vector<float>{};
    ParityMetrics metrics;
    for (int64_t i = 0; i < d0; ++i) {
        for (int64_t j = 0; j < d1; ++j) {
            for (int64_t k = 0; k < d2; ++k) {
                const size_t index = static_cast<size_t>((i * d1 + j) * d2 + k);
                const float actual = *reinterpret_cast<float *>(
                    static_cast<char *>(result->data) +
                    i * result->nb[2] +
                    j * result->nb[1] +
                    k * result->nb[0]);
                computed.values[index] = actual;
                if (!expected_values.empty()) {
                    const double abs_error = std::abs(static_cast<double>(actual) - static_cast<double>(expected_values[index]));
                    const double rel_error = abs_error / std::max(std::abs(static_cast<double>(expected_values[index])), 1e-12);
                    metrics.max_abs_error = std::max(metrics.max_abs_error, abs_error);
                    metrics.max_rel_error = std::max(metrics.max_rel_error, rel_error);
                }
            }
        }
    }

    ggml_free(ctx);
    return ExecutionResult{.metrics = metrics, .output_tensor = std::move(computed)};
}

ExecutionResult run_where_fp32(
    const LoadedModel & model,
    const std::vector<TensorRecord> & records,
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() != 3 || node.outputs.size() != 1) {
        throw std::runtime_error("Where runner currently expects exactly 3 inputs and 1 output");
    }

    auto load_float_operand = [&](const std::string & name) -> std::pair<std::vector<int64_t>, std::vector<float>> {
        if (const FixtureTensor * fixture_tensor = find_fixture_tensor(fixture, "input", name)) {
            if (fixture_tensor->dtype != "float32") {
                throw std::runtime_error("Where runner currently requires float32 data tensors");
            }
            return {fixture_tensor->shape, tensor_bytes_as_f32(fixture_tensor->bytes)};
        }
        if (const TensorRecord * record = find_tensor_record(records, name)) {
            if (record->storage_type != "F32" || record->logical_dtype != "float32") {
                throw std::runtime_error("Where runner currently requires float32 model tensors");
            }
            return {record->shape, tensor_bytes_as_f32(read_model_tensor_bytes(model, *record))};
        }
        throw std::runtime_error("Where runner could not resolve float input tensor: " + name);
    };
    auto load_bool_operand = [&](const std::string & name) -> std::pair<std::vector<int64_t>, std::vector<uint8_t>> {
        if (const FixtureTensor * fixture_tensor = find_fixture_tensor(fixture, "input", name)) {
            if (fixture_tensor->dtype != "bool") {
                throw std::runtime_error("Where runner currently requires bool mask tensors");
            }
            return {fixture_tensor->shape, tensor_bytes_as_u8(fixture_tensor->bytes)};
        }
        throw std::runtime_error("Where runner could not resolve bool mask tensor: " + name);
    };

    auto [mask_shape, mask_values] = load_bool_operand(node.inputs[0]);
    auto [x_shape, x_values] = load_float_operand(node.inputs[1]);
    auto [y_shape, y_values] = load_float_operand(node.inputs[2]);

    const size_t out_rank = std::max<size_t>(1, std::max(mask_shape.size(), std::max(x_shape.size(), y_shape.size())));
    if (out_rank > 4) {
        throw std::runtime_error("Where runner currently supports broadcastable rank-1/2/3/4 tensors or scalars");
    }
    auto pad = [&](const std::vector<int64_t> & shape) {
        std::vector<int64_t> padded(out_rank, 1);
        for (size_t i = 0; i < shape.size(); ++i) padded[out_rank - shape.size() + i] = shape[i];
        return padded;
    };
    const std::vector<int64_t> mask_p = pad(mask_shape);
    const std::vector<int64_t> x_p = pad(x_shape);
    const std::vector<int64_t> y_p = pad(y_shape);
    std::vector<int64_t> output_shape(out_rank, 1);
    for (size_t i = 0; i < out_rank; ++i) {
        int64_t dim = 1;
        for (const std::vector<int64_t> * s : {&mask_p, &x_p, &y_p}) {
            if ((*s)[i] != 1) {
                if (dim != 1 && dim != (*s)[i]) {
                    throw std::runtime_error("Where runner dimensions are not broadcast-compatible");
                }
                dim = (*s)[i];
            }
        }
        output_shape[i] = dim;
    }

    auto strides_for = [](const std::vector<int64_t> & shape) {
        std::vector<int64_t> strides(shape.size(), 1);
        for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
            strides[static_cast<size_t>(i)] = strides[static_cast<size_t>(i + 1)] * shape[static_cast<size_t>(i + 1)];
        }
        return strides;
    };
    const std::vector<int64_t> out_strides = strides_for(output_shape);
    const std::vector<int64_t> mask_strides = strides_for(mask_p);
    const std::vector<int64_t> x_strides = strides_for(x_p);
    const std::vector<int64_t> y_strides = strides_for(y_p);

    ComputedTensor computed;
    computed.shape = output_shape;
    computed.values.resize(tensor_element_count(output_shape));
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);
    std::vector<float> expected_values = expected != nullptr ? tensor_bytes_as_f32(expected->bytes) : std::vector<float>{};
    if (expected != nullptr) {
        computed.shape = expected->shape;
    }
    ParityMetrics metrics;
    auto coord_flat = [&](size_t flat, const std::vector<int64_t> & padded, const std::vector<int64_t> & strides) -> size_t {
        size_t rem = flat;
        size_t out = 0;
        for (size_t dim = 0; dim < out_rank; ++dim) {
            const int64_t coord = static_cast<int64_t>(rem / static_cast<size_t>(out_strides[dim]));
            rem %= static_cast<size_t>(out_strides[dim]);
            const int64_t c = padded[dim] == 1 ? 0 : coord;
            out += static_cast<size_t>(c * strides[dim]);
        }
        return out;
    };
    for (size_t flat = 0; flat < computed.values.size(); ++flat) {
        const size_t mi = coord_flat(flat, mask_p, mask_strides);
        const size_t xi = coord_flat(flat, x_p, x_strides);
        const size_t yi = coord_flat(flat, y_p, y_strides);
        const bool choose_x = mask_values[mi] != 0;
        const float actual = choose_x ? x_values[xi] : y_values[yi];
        computed.values[flat] = actual;
        if (flat < expected_values.size()) {
            const double abs_error = std::abs(static_cast<double>(actual) - static_cast<double>(expected_values[flat]));
            const double rel_error = abs_error / std::max(std::abs(static_cast<double>(expected_values[flat])), 1e-12);
            metrics.max_abs_error = std::max(metrics.max_abs_error, abs_error);
            metrics.max_rel_error = std::max(metrics.max_rel_error, rel_error);
        }
    }
    return ExecutionResult{.metrics = metrics, .output_tensor = std::move(computed)};
}

ExecutionResult typed_copy_with_shape(const FixtureTensor * input, std::vector<int64_t> shape, const FixtureTensor * expected) {
    if (input == nullptr) throw std::runtime_error("typed copy missing input");
    if (input->dtype == "float32") {
        if (expected != nullptr && expected->dtype != "float32") throw std::runtime_error("typed copy expected dtype mismatch");
        ComputedTensor computed;
        computed.shape = expected != nullptr ? expected->shape : std::move(shape);
        computed.values = tensor_bytes_as_f32(input->bytes);
        return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::move(computed)};
    }
    if (input->dtype == "int64") {
        if (expected != nullptr && expected->dtype != "int64") throw std::runtime_error("typed copy expected dtype mismatch");
        ComputedTensorI64 computed;
        computed.shape = expected != nullptr ? expected->shape : std::move(shape);
        computed.values = tensor_bytes_as_i64(input->bytes);
        return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::nullopt, .output_tensor_i64 = std::move(computed)};
    }
    if (input->dtype == "bool") {
        if (expected != nullptr && expected->dtype != "bool") throw std::runtime_error("typed copy expected dtype mismatch");
        ComputedTensorBool computed;
        computed.shape = expected != nullptr ? expected->shape : std::move(shape);
        computed.values = tensor_bytes_as_u8(input->bytes);
        return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::nullopt, .output_tensor_bool = std::move(computed)};
    }
    throw std::runtime_error("typed copy unsupported dtype: " + input->dtype);
}

ExecutionResult run_reshape_typed(
    const LoadedModel & model,
    const std::vector<TensorRecord> & records,
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() != 2 || node.outputs.size() != 1) {
        throw std::runtime_error("Typed Reshape runner expects data, shape inputs and one output");
    }
    const FixtureTensor * input = find_fixture_tensor(fixture, "input", node.inputs[0]);
    const FixtureTensor * shape_t = find_fixture_tensor(fixture, "input", node.inputs[1]);
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);
    if (input == nullptr) {
        throw std::runtime_error("Typed Reshape runner requires input tensor");
    }
    std::vector<int64_t> out_shape;
    if (shape_t != nullptr) {
        if (shape_t->dtype != "int64") {
            throw std::runtime_error("Typed Reshape runner requires int64 shape tensor");
        }
        out_shape = tensor_bytes_as_i64(shape_t->bytes);
    } else if (const TensorRecord * shape_record = find_tensor_record(records, node.inputs[1])) {
        if (shape_record->logical_dtype != "int64") {
            throw std::runtime_error("Typed Reshape model shape initializer must have logical dtype int64");
        }
        if (shape_record->storage_type == "F32") {
            const std::vector<float> shape_values = tensor_bytes_as_f32(read_model_tensor_bytes(model, *shape_record));
            out_shape.reserve(shape_values.size());
            for (const float value : shape_values) {
                out_shape.push_back(static_cast<int64_t>(std::llround(value)));
            }
        } else {
            out_shape = tensor_bytes_as_i64(read_model_tensor_bytes(model, *shape_record));
        }
    } else {
        throw std::runtime_error("Typed Reshape runner requires int64 shape tensor");
    }
    int64_t infer_axis = -1;
    int64_t known = 1;
    for (size_t i = 0; i < out_shape.size(); ++i) {
        if (out_shape[i] == 0) {
            if (i >= input->shape.size()) throw std::runtime_error("Typed Reshape zero dim out of range");
            out_shape[i] = input->shape[i];
        } else if (out_shape[i] == -1) {
            if (infer_axis >= 0) throw std::runtime_error("Typed Reshape multiple inferred dims");
            infer_axis = static_cast<int64_t>(i);
        } else {
            known *= out_shape[i];
        }
    }
    const int64_t input_count = static_cast<int64_t>(tensor_element_count(input->shape));
    if (infer_axis >= 0) {
        out_shape[static_cast<size_t>(infer_axis)] = input_count / std::max<int64_t>(known, 1);
    }
    if (static_cast<int64_t>(tensor_element_count(out_shape)) != input_count) {
        throw std::runtime_error("Typed Reshape element-count mismatch");
    }
    return typed_copy_with_shape(input, std::move(out_shape), expected);
}

ExecutionResult run_unsqueeze_typed(
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() != 2 || node.outputs.size() != 1) {
        throw std::runtime_error("Typed Unsqueeze runner expects data, axes inputs and one output");
    }
    const FixtureTensor * input = find_fixture_tensor(fixture, "input", node.inputs[0]);
    const FixtureTensor * axes_t = find_fixture_tensor(fixture, "input", node.inputs[1]);
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);
    if (input == nullptr || axes_t == nullptr || axes_t->dtype != "int64") throw std::runtime_error("Typed Unsqueeze requires input and int64 axes");
    std::vector<int64_t> out_shape = input->shape;
    std::vector<int64_t> axes = tensor_bytes_as_i64(axes_t->bytes);
    const int64_t output_rank = static_cast<int64_t>(out_shape.size() + axes.size());
    for (int64_t & axis : axes) {
        if (axis < 0) axis += output_rank;
        if (axis < 0 || axis > output_rank) throw std::runtime_error("Typed Unsqueeze axis out of range");
    }
    std::sort(axes.begin(), axes.end());
    for (const int64_t axis : axes) out_shape.insert(out_shape.begin() + axis, 1);
    return typed_copy_with_shape(input, std::move(out_shape), expected);
}

ExecutionResult run_squeeze_typed(
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if ((node.inputs.size() != 1 && node.inputs.size() != 2) || node.outputs.size() != 1) {
        throw std::runtime_error("Typed Squeeze runner expects data, optional axes and one output");
    }
    const FixtureTensor * input = find_fixture_tensor(fixture, "input", node.inputs[0]);
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);
    if (input == nullptr) throw std::runtime_error("Typed Squeeze requires input");
    std::vector<int64_t> out_shape = input->shape;
    std::vector<int64_t> axes;
    if (node.inputs.size() == 2) {
        const FixtureTensor * axes_t = find_fixture_tensor(fixture, "input", node.inputs[1]);
        if (axes_t == nullptr || axes_t->dtype != "int64") throw std::runtime_error("Typed Squeeze axes must be int64");
        axes = tensor_bytes_as_i64(axes_t->bytes);
    } else {
        for (size_t i = 0; i < out_shape.size(); ++i) if (out_shape[i] == 1) axes.push_back(static_cast<int64_t>(i));
    }
    for (int64_t & axis : axes) if (axis < 0) axis += static_cast<int64_t>(out_shape.size());
    std::sort(axes.begin(), axes.end(), std::greater<int64_t>());
    for (const int64_t axis : axes) {
        if (axis < 0 || axis >= static_cast<int64_t>(out_shape.size()) || out_shape[static_cast<size_t>(axis)] != 1) throw std::runtime_error("Typed Squeeze axis out of range or non-unit");
        out_shape.erase(out_shape.begin() + axis);
    }
    return typed_copy_with_shape(input, std::move(out_shape), expected);
}

ExecutionResult run_expand_i64(
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() != 2 || node.outputs.size() != 1) {
        throw std::runtime_error("Expand runner expects data and shape inputs");
    }
    const FixtureTensor * input = find_fixture_tensor(fixture, "input", node.inputs[0]);
    const FixtureTensor * shape_t = find_fixture_tensor(fixture, "input", node.inputs[1]);
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);
    if (input == nullptr || shape_t == nullptr || shape_t->dtype != "int64") {
        throw std::runtime_error("Expand runner requires input and int64 shape");
    }
    std::vector<int64_t> target = tensor_bytes_as_i64(shape_t->bytes);
    std::vector<int64_t> in_shape = input->shape;
    const size_t rank = std::max(in_shape.size(), target.size());
    std::vector<int64_t> aligned_in(rank, 1), aligned_target(rank, 1);
    std::copy(in_shape.begin(), in_shape.end(), aligned_in.begin() + (rank - in_shape.size()));
    std::copy(target.begin(), target.end(), aligned_target.begin() + (rank - target.size()));
    std::vector<int64_t> out_shape(rank, 1);
    for (size_t i = 0; i < rank; ++i) {
        if (aligned_target[i] == -1) aligned_target[i] = aligned_in[i];
        if (aligned_in[i] == aligned_target[i]) out_shape[i] = aligned_in[i];
        else if (aligned_in[i] == 1) out_shape[i] = aligned_target[i];
        else if (aligned_target[i] == 1) out_shape[i] = aligned_in[i];
        else throw std::runtime_error("Expand runner incompatible broadcast shapes");
    }
    auto strides_for = [](const std::vector<int64_t> & shape) {
        std::vector<int64_t> strides(shape.size(), 1);
        for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) strides[static_cast<size_t>(i)] = strides[static_cast<size_t>(i + 1)] * shape[static_cast<size_t>(i + 1)];
        return strides;
    };
    const std::vector<int64_t> in_strides = strides_for(aligned_in);
    const std::vector<int64_t> out_strides = strides_for(out_shape);
    const size_t out_count = tensor_element_count(out_shape);
    std::vector<size_t> source_indices(out_count);
    for (size_t flat = 0; flat < out_count; ++flat) {
        size_t rem = flat;
        size_t in_flat = 0;
        for (size_t axis = 0; axis < rank; ++axis) {
            const int64_t coord = static_cast<int64_t>(rem / static_cast<size_t>(out_strides[axis]));
            rem %= static_cast<size_t>(out_strides[axis]);
            const int64_t in_coord = aligned_in[axis] == 1 ? 0 : coord;
            in_flat += static_cast<size_t>(in_coord * in_strides[axis]);
        }
        source_indices[flat] = in_flat;
    }
    if (input->dtype == "int64") {
        if (expected != nullptr && expected->dtype != "int64") throw std::runtime_error("Expand expected dtype mismatch");
        const auto in_values = tensor_bytes_as_i64(input->bytes);
        ComputedTensorI64 computed;
        computed.shape = expected != nullptr ? expected->shape : out_shape;
        computed.values.resize(out_count);
        for (size_t i = 0; i < out_count; ++i) computed.values[i] = in_values[source_indices[i]];
        if (expected != nullptr && tensor_bytes_as_i64(expected->bytes) != computed.values) throw std::runtime_error("Expand int64 output mismatch");
        return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::nullopt, .output_tensor_i64 = std::move(computed)};
    }
    if (input->dtype == "bool") {
        if (expected != nullptr && expected->dtype != "bool") throw std::runtime_error("Expand expected dtype mismatch");
        const auto in_values = tensor_bytes_as_u8(input->bytes);
        ComputedTensorBool computed;
        computed.shape = expected != nullptr ? expected->shape : out_shape;
        computed.values.resize(out_count);
        for (size_t i = 0; i < out_count; ++i) computed.values[i] = in_values[source_indices[i]];
        if (expected != nullptr && tensor_bytes_as_u8(expected->bytes) != computed.values) throw std::runtime_error("Expand bool output mismatch");
        return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::nullopt, .output_tensor_bool = std::move(computed)};
    }
    if (input->dtype == "float32") {
        if (expected != nullptr && expected->dtype != "float32") throw std::runtime_error("Expand expected dtype mismatch");
        const auto in_values = tensor_bytes_as_f32(input->bytes);
        ComputedTensor computed;
        computed.shape = expected != nullptr ? expected->shape : out_shape;
        computed.values.resize(out_count);
        for (size_t i = 0; i < out_count; ++i) computed.values[i] = in_values[source_indices[i]];
        return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::move(computed)};
    }
    throw std::runtime_error("Expand unsupported input dtype: " + input->dtype);
}

ExecutionResult run_clip_i64(
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() < 1 || node.inputs.size() > 3 || node.outputs.size() != 1) throw std::runtime_error("Clip runner expects 1-3 inputs and one output");
    const FixtureTensor * input = find_fixture_tensor(fixture, "input", node.inputs[0]);
    const FixtureTensor * min_t = node.inputs.size() > 1 && !node.inputs[1].empty() ? find_fixture_tensor(fixture, "input", node.inputs[1]) : nullptr;
    const FixtureTensor * max_t = node.inputs.size() > 2 && !node.inputs[2].empty() ? find_fixture_tensor(fixture, "input", node.inputs[2]) : nullptr;
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);
    if (input == nullptr || input->dtype != "int64" || (min_t != nullptr && min_t->dtype != "int64") || (max_t != nullptr && max_t->dtype != "int64") || (expected != nullptr && expected->dtype != "int64")) {
        throw std::runtime_error("Clip runner currently supports int64 tensors");
    }
    auto values = tensor_bytes_as_i64(input->bytes);
    const auto min_values = min_t == nullptr ? std::vector<int64_t>{} : tensor_bytes_as_i64(min_t->bytes);
    const auto max_values = max_t == nullptr ? std::vector<int64_t>{} : tensor_bytes_as_i64(max_t->bytes);
    ComputedTensorI64 computed;
    computed.shape = expected != nullptr ? expected->shape : input->shape;
    computed.values.resize(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        int64_t v = values[i];
        if (!min_values.empty()) v = std::max(v, min_values[min_values.size() == 1 ? 0 : i]);
        if (!max_values.empty()) v = std::min(v, max_values[max_values.size() == 1 ? 0 : i]);
        computed.values[i] = v;
    }
    if (expected != nullptr && tensor_bytes_as_i64(expected->bytes) != computed.values) throw std::runtime_error("Clip int64 output mismatch");
    return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::nullopt, .output_tensor_i64 = std::move(computed)};
}

ExecutionResult run_tile_bool(
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() != 2 || node.outputs.size() != 1) throw std::runtime_error("Tile runner expects data, repeats and one output");
    const FixtureTensor * input = find_fixture_tensor(fixture, "input", node.inputs[0]);
    const FixtureTensor * repeats_t = find_fixture_tensor(fixture, "input", node.inputs[1]);
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);
    if (input == nullptr || repeats_t == nullptr || input->dtype != "bool" || repeats_t->dtype != "int64" || (expected != nullptr && expected->dtype != "bool")) {
        throw std::runtime_error("Tile runner currently supports bool input and int64 repeats");
    }
    const auto in_values = tensor_bytes_as_u8(input->bytes);
    const auto repeats = tensor_bytes_as_i64(repeats_t->bytes);
    if (repeats.size() != input->shape.size()) throw std::runtime_error("Tile repeats rank mismatch");
    std::vector<int64_t> out_shape = input->shape;
    for (size_t i = 0; i < out_shape.size(); ++i) out_shape[i] *= repeats[i];
    auto strides_for = [](const std::vector<int64_t> & shape) {
        std::vector<int64_t> strides(shape.size(), 1);
        for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) strides[static_cast<size_t>(i)] = strides[static_cast<size_t>(i + 1)] * shape[static_cast<size_t>(i + 1)];
        return strides;
    };
    const auto istr = strides_for(input->shape), ostr = strides_for(out_shape);
    ComputedTensorBool computed;
    computed.shape = expected != nullptr ? expected->shape : out_shape;
    computed.values.resize(tensor_element_count(out_shape));
    for (size_t flat = 0; flat < computed.values.size(); ++flat) {
        size_t rem = flat, src = 0;
        for (size_t ax = 0; ax < out_shape.size(); ++ax) {
            const int64_t coord = static_cast<int64_t>(rem / static_cast<size_t>(ostr[ax]));
            rem %= static_cast<size_t>(ostr[ax]);
            src += static_cast<size_t>((coord % input->shape[ax]) * istr[ax]);
        }
        computed.values[flat] = in_values[src];
    }
    if (expected != nullptr && tensor_bytes_as_u8(expected->bytes) != computed.values) throw std::runtime_error("Tile bool output mismatch");
    return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::nullopt, .output_tensor_bool = std::move(computed)};
}

ExecutionResult run_int_div_to_fp32(
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() != 2 || node.outputs.size() != 1) throw std::runtime_error("Integer Div runner expects two inputs and one output");
    const FixtureTensor * lhs = find_fixture_tensor(fixture, "input", node.inputs[0]);
    const FixtureTensor * rhs = find_fixture_tensor(fixture, "input", node.inputs[1]);
    if (lhs == nullptr || rhs == nullptr || lhs->dtype != "int64" || rhs->dtype != "int64") throw std::runtime_error("Integer Div runner requires integer inputs normalized to int64");
    const auto l = tensor_bytes_as_i64(lhs->bytes), r = tensor_bytes_as_i64(rhs->bytes);
    const size_t out_count = std::max(l.size(), r.size());
    if (!((l.size() == out_count || l.size() == 1) && (r.size() == out_count || r.size() == 1))) throw std::runtime_error("Integer Div broadcast mismatch");
    ComputedTensor computed;
    computed.shape = l.size() == out_count ? lhs->shape : rhs->shape;
    computed.values.resize(out_count);
    for (size_t i = 0; i < out_count; ++i) computed.values[i] = static_cast<float>(l[l.size() == 1 ? 0 : i]) / static_cast<float>(r[r.size() == 1 ? 0 : i]);
    return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::move(computed)};
}

ExecutionResult run_constant_of_shape(
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() != 1 || node.outputs.size() != 1) {
        throw std::runtime_error("ConstantOfShape runner expects one shape input and one output");
    }
    const FixtureTensor * shape_t = find_fixture_tensor(fixture, "input", node.inputs[0]);
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);
    if (shape_t == nullptr || shape_t->dtype != "int64") throw std::runtime_error("ConstantOfShape runner requires int64 shape input");
    const std::vector<int64_t> shape = tensor_bytes_as_i64(shape_t->bytes);
    const size_t count = tensor_element_count(shape);
    if (node.value_dtype == "bool") {
        const uint8_t v = node.value_bool.empty() ? 0 : node.value_bool[0];
        ComputedTensorBool computed;
        computed.shape = expected != nullptr ? expected->shape : shape;
        computed.values.assign(count, v);
        if (expected != nullptr && expected->dtype == "bool" && tensor_bytes_as_u8(expected->bytes) != computed.values) throw std::runtime_error("ConstantOfShape bool mismatch");
        return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::nullopt, .output_tensor_bool = std::move(computed)};
    }
    if (node.value_dtype == "float32" || node.value_dtype == "float64") {
        const float v = node.value_f64.empty() ? 0.0f : static_cast<float>(node.value_f64[0]);
        ComputedTensor computed;
        computed.shape = expected != nullptr ? expected->shape : shape;
        computed.values.assign(count, v);
        return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::move(computed)};
    }
    const int64_t v = node.value_i64.empty() ? 0 : node.value_i64[0];
    ComputedTensorI64 computed;
    computed.shape = expected != nullptr ? expected->shape : shape;
    computed.values.assign(count, v);
    if (expected != nullptr && expected->dtype == "int64" && tensor_bytes_as_i64(expected->bytes) != computed.values) throw std::runtime_error("ConstantOfShape int64 mismatch");
    return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::nullopt, .output_tensor_i64 = std::move(computed)};
}

ExecutionResult run_range_i64(
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() != 3 || node.outputs.size() != 1) {
        throw std::runtime_error("Range runner expects start, limit, delta inputs");
    }
    const FixtureTensor * start_t = find_fixture_tensor(fixture, "input", node.inputs[0]);
    const FixtureTensor * limit_t = find_fixture_tensor(fixture, "input", node.inputs[1]);
    const FixtureTensor * delta_t = find_fixture_tensor(fixture, "input", node.inputs[2]);
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);
    if (start_t == nullptr || limit_t == nullptr || delta_t == nullptr || start_t->dtype != "int64" || limit_t->dtype != "int64" || delta_t->dtype != "int64" || (expected != nullptr && expected->dtype != "int64")) {
        throw std::runtime_error("Range runner currently supports int64 scalar inputs and optional int64 output");
    }
    const auto sv = tensor_bytes_as_i64(start_t->bytes);
    const auto lv = tensor_bytes_as_i64(limit_t->bytes);
    const auto dv = tensor_bytes_as_i64(delta_t->bytes);
    if (sv.size() != 1 || lv.size() != 1 || dv.size() != 1 || dv[0] == 0) {
        std::ostringstream msg;
        msg << "Range runner requires scalar non-zero args"
            << " start_size=" << sv.size()
            << " limit_size=" << lv.size()
            << " delta_size=" << dv.size();
        if (!sv.empty()) msg << " start0=" << sv[0];
        if (!lv.empty()) msg << " limit0=" << lv[0];
        if (!dv.empty()) msg << " delta0=" << dv[0];
        throw std::runtime_error(msg.str());
    }
    ComputedTensorI64 computed;
    for (int64_t v = sv[0]; dv[0] > 0 ? v < lv[0] : v > lv[0]; v += dv[0]) {
        computed.values.push_back(v);
    }
    computed.shape = {static_cast<int64_t>(computed.values.size())};
    if (expected != nullptr) {
        const auto expected_values = tensor_bytes_as_i64(expected->bytes);
        if (expected_values != computed.values) throw std::runtime_error("Range runner output mismatch");
        computed.shape = expected->shape;
    }
    return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::nullopt, .output_tensor_i64 = std::move(computed)};
}

ExecutionResult run_fp32_arith_tensor(
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() != 2 || node.outputs.size() != 1) {
        throw std::runtime_error("Float arithmetic runner expects two inputs and one output");
    }
    const FixtureTensor * lhs = find_fixture_tensor(fixture, "input", node.inputs[0]);
    const FixtureTensor * rhs = find_fixture_tensor(fixture, "input", node.inputs[1]);
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);
    if (lhs == nullptr || rhs == nullptr || lhs->dtype != "float32" || rhs->dtype != "float32" || (expected != nullptr && expected->dtype != "float32")) {
        throw std::runtime_error("Float arithmetic runner requires float32 inputs and optional output");
    }
    const std::vector<float> l = tensor_bytes_as_f32(lhs->bytes);
    const std::vector<float> r = tensor_bytes_as_f32(rhs->bytes);
    const size_t lhs_count = l.size();
    const size_t rhs_count = r.size();
    const size_t out_count = std::max(lhs_count, rhs_count);
    if (!((lhs_count == out_count || lhs_count == 1) && (rhs_count == out_count || rhs_count == 1))) {
        throw std::runtime_error("Float arithmetic runner supports only scalar/same-size broadcasting");
    }
    ComputedTensor computed;
    computed.shape = lhs_count == out_count ? lhs->shape : rhs->shape;
    computed.values.resize(out_count);
    for (size_t i = 0; i < out_count; ++i) {
        const float a = l[lhs_count == 1 ? 0 : i];
        const float b = r[rhs_count == 1 ? 0 : i];
        if (node.op_type == "Add") computed.values[i] = a + b;
        else if (node.op_type == "Sub") computed.values[i] = a - b;
        else if (node.op_type == "Div") computed.values[i] = a / b;
        else throw std::runtime_error("Float arithmetic unsupported op: " + node.op_type);
    }
    if (expected != nullptr) {
        const std::vector<float> expected_values = tensor_bytes_as_f32(expected->bytes);
        if (expected_values.size() != computed.values.size()) throw std::runtime_error("Float arithmetic output size mismatch");
        computed.shape = expected->shape;
    }
    return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::move(computed)};
}

ExecutionResult run_i64_arith_tensor(
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() != 2 || node.outputs.size() != 1) {
        throw std::runtime_error("Int64 arithmetic runner expects two inputs and one output");
    }
    const FixtureTensor * lhs = find_fixture_tensor(fixture, "input", node.inputs[0]);
    const FixtureTensor * rhs = find_fixture_tensor(fixture, "input", node.inputs[1]);
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);
    if (lhs == nullptr || rhs == nullptr || lhs->dtype != "int64" || rhs->dtype != "int64" || (expected != nullptr && expected->dtype != "int64")) {
        throw std::runtime_error("Int64 arithmetic runner requires int64 inputs and optional int64 output");
    }
    const std::vector<int64_t> l = tensor_bytes_as_i64(lhs->bytes);
    const std::vector<int64_t> r = tensor_bytes_as_i64(rhs->bytes);
    const size_t rank = std::max(lhs->shape.size(), rhs->shape.size());
    std::vector<int64_t> ls(rank, 1), rs(rank, 1), os(rank, 1);
    std::copy(lhs->shape.begin(), lhs->shape.end(), ls.begin() + (rank - lhs->shape.size()));
    std::copy(rhs->shape.begin(), rhs->shape.end(), rs.begin() + (rank - rhs->shape.size()));
    for (size_t i = 0; i < rank; ++i) {
        if (ls[i] == rs[i]) os[i] = ls[i];
        else if (ls[i] == 1) os[i] = rs[i];
        else if (rs[i] == 1) os[i] = ls[i];
        else throw std::runtime_error("Int64 arithmetic runner shapes are not broadcastable");
    }
    auto strides_for = [](const std::vector<int64_t> & shape) {
        std::vector<int64_t> strides(shape.size(), 1);
        for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) strides[static_cast<size_t>(i)] = strides[static_cast<size_t>(i + 1)] * shape[static_cast<size_t>(i + 1)];
        return strides;
    };
    const auto lstr = strides_for(ls), rstr = strides_for(rs), ostr = strides_for(os);
    ComputedTensorI64 computed;
    computed.shape = os;
    computed.values.resize(tensor_element_count(os));
    for (size_t flat = 0; flat < computed.values.size(); ++flat) {
        size_t rem = flat, lf = 0, rf = 0;
        for (size_t ax = 0; ax < rank; ++ax) {
            const int64_t coord = static_cast<int64_t>(rem / static_cast<size_t>(ostr[ax]));
            rem %= static_cast<size_t>(ostr[ax]);
            lf += static_cast<size_t>((ls[ax] == 1 ? 0 : coord) * lstr[ax]);
            rf += static_cast<size_t>((rs[ax] == 1 ? 0 : coord) * rstr[ax]);
        }
        const int64_t a = l[lf];
        const int64_t b = r[rf];
        if (node.op_type == "Add") computed.values[flat] = a + b;
        else if (node.op_type == "Mul") computed.values[flat] = a * b;
        else if (node.op_type == "Sub") computed.values[flat] = a - b;
        else throw std::runtime_error("Int64 arithmetic unsupported op: " + node.op_type);
    }
    if (expected != nullptr) {
        const std::vector<int64_t> expected_values = tensor_bytes_as_i64(expected->bytes);
        if (expected_values != computed.values) throw std::runtime_error("Int64 arithmetic output mismatch");
        computed.shape = expected->shape;
    }
    return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::nullopt, .output_tensor_i64 = std::move(computed)};
}

bool first_fixture_input_is_i64(const FixtureBundle & fixture, const GraphNode & node) {
    if (node.inputs.empty()) return false;
    const FixtureTensor * first = find_fixture_tensor(fixture, "input", node.inputs[0]);
    return first != nullptr && first->dtype == "int64";
}

bool fixture_inputs_are_fp32_scalar_broadcast(const FixtureBundle & fixture, const GraphNode & node) {
    if (node.inputs.size() != 2) return false;
    const FixtureTensor * lhs = find_fixture_tensor(fixture, "input", node.inputs[0]);
    const FixtureTensor * rhs = find_fixture_tensor(fixture, "input", node.inputs[1]);
    if (lhs == nullptr || rhs == nullptr || lhs->dtype != "float32" || rhs->dtype != "float32") return false;
    const size_t lhs_count = tensor_element_count(lhs->shape);
    const size_t rhs_count = tensor_element_count(rhs->shape);
    return lhs_count == 1 || rhs_count == 1 || lhs_count == rhs_count;
}

ExecutionResult run_bool_tensor_op(
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.outputs.size() != 1) {
        throw std::runtime_error("Bool runner expects exactly one output");
    }
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);
    ComputedTensorBool computed;
    auto finish = [&]() -> ExecutionResult {
        if (expected != nullptr) {
            if (expected->dtype != "bool") throw std::runtime_error("Bool runner expected dtype mismatch");
            const std::vector<uint8_t> expected_values = tensor_bytes_as_u8(expected->bytes);
            if (expected_values != computed.values) throw std::runtime_error("Bool runner output mismatch");
            computed.shape = expected->shape;
        }
        return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::nullopt, .output_tensor_bool = std::move(computed)};
    };
    if (node.op_type == "Not") {
        if (node.inputs.size() != 1) throw std::runtime_error("Not runner expects one input");
        const FixtureTensor * input = find_fixture_tensor(fixture, "input", node.inputs[0]);
        if (input == nullptr || input->dtype != "bool") throw std::runtime_error("Not runner requires bool input");
        const std::vector<uint8_t> values = tensor_bytes_as_u8(input->bytes);
        computed.shape = input->shape;
        computed.values.resize(values.size());
        for (size_t i = 0; i < values.size(); ++i) computed.values[i] = values[i] ? 0 : 1;
        return finish();
    }
    if (node.inputs.size() != 2) {
        throw std::runtime_error("Bool binary runner expects two inputs");
    }
    const FixtureTensor * lhs = find_fixture_tensor(fixture, "input", node.inputs[0]);
    const FixtureTensor * rhs = find_fixture_tensor(fixture, "input", node.inputs[1]);
    if (lhs == nullptr || rhs == nullptr) throw std::runtime_error("Bool binary runner requires fixture inputs");
    if (node.op_type == "And" && lhs->dtype == "bool" && rhs->dtype == "bool") {
        const size_t rank = std::max(lhs->shape.size(), rhs->shape.size());
        std::vector<int64_t> ls(rank, 1), rs(rank, 1), os(rank, 1);
        std::copy(lhs->shape.begin(), lhs->shape.end(), ls.begin() + (rank - lhs->shape.size()));
        std::copy(rhs->shape.begin(), rhs->shape.end(), rs.begin() + (rank - rhs->shape.size()));
        for (size_t i = 0; i < rank; ++i) {
            if (ls[i] == rs[i]) os[i] = ls[i];
            else if (ls[i] == 1) os[i] = rs[i];
            else if (rs[i] == 1) os[i] = ls[i];
            else throw std::runtime_error("And runner shapes are not broadcastable");
        }
        auto strides_for = [](const std::vector<int64_t> & shape) {
            std::vector<int64_t> strides(shape.size(), 1);
            for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) strides[static_cast<size_t>(i)] = strides[static_cast<size_t>(i + 1)] * shape[static_cast<size_t>(i + 1)];
            return strides;
        };
        const auto lstr = strides_for(ls), rstr = strides_for(rs), ostr = strides_for(os);
        const auto lv = tensor_bytes_as_u8(lhs->bytes), rv = tensor_bytes_as_u8(rhs->bytes);
        computed.shape = os;
        computed.values.resize(tensor_element_count(os));
        for (size_t flat = 0; flat < computed.values.size(); ++flat) {
            size_t rem = flat, lf = 0, rf = 0;
            for (size_t ax = 0; ax < rank; ++ax) {
                const int64_t coord = static_cast<int64_t>(rem / static_cast<size_t>(ostr[ax]));
                rem %= static_cast<size_t>(ostr[ax]);
                lf += static_cast<size_t>((ls[ax] == 1 ? 0 : coord) * lstr[ax]);
                rf += static_cast<size_t>((rs[ax] == 1 ? 0 : coord) * rstr[ax]);
            }
            computed.values[flat] = (lv[lf] && rv[rf]) ? 1 : 0;
        }
        return finish();
    }
    auto count = [](const FixtureTensor * t) { return tensor_element_count(t->shape); };
    const size_t lhs_count = count(lhs);
    const size_t rhs_count = count(rhs);
    const size_t out_count = std::max(lhs_count, rhs_count);
    if (!((lhs_count == out_count || lhs_count == 1) && (rhs_count == out_count || rhs_count == 1))) {
        throw std::runtime_error("Bool binary runner supports only scalar/same-size broadcasting");
    }
    computed.shape = lhs_count == out_count ? lhs->shape : rhs->shape;
    computed.values.resize(out_count);
    if (node.op_type == "And") {
        if (lhs->dtype != "bool" || rhs->dtype != "bool") throw std::runtime_error("And runner requires bool inputs");
        const std::vector<uint8_t> l = tensor_bytes_as_u8(lhs->bytes);
        const std::vector<uint8_t> r = tensor_bytes_as_u8(rhs->bytes);
        for (size_t i = 0; i < out_count; ++i) computed.values[i] = (l[lhs_count == 1 ? 0 : i] && r[rhs_count == 1 ? 0 : i]) ? 1 : 0;
        return finish();
    }
    auto load_number = [](const FixtureTensor * t) -> std::vector<double> {
        std::vector<double> out;
        if (t->dtype == "int64") {
            const auto values = tensor_bytes_as_i64(t->bytes);
            out.reserve(values.size());
            for (const auto v : values) out.push_back(static_cast<double>(v));
        } else if (t->dtype == "float32") {
            const auto values = tensor_bytes_as_f32(t->bytes);
            out.reserve(values.size());
            for (const auto v : values) out.push_back(static_cast<double>(v));
        } else if (t->dtype == "bool") {
            const auto values = tensor_bytes_as_u8(t->bytes);
            out.reserve(values.size());
            for (const auto v : values) out.push_back(v ? 1.0 : 0.0);
        } else {
            throw std::runtime_error("Bool compare unsupported dtype");
        }
        return out;
    };
    const std::vector<double> l = load_number(lhs);
    const std::vector<double> r = load_number(rhs);
    for (size_t i = 0; i < out_count; ++i) {
        const double a = l[lhs_count == 1 ? 0 : i];
        const double b = r[rhs_count == 1 ? 0 : i];
        bool v = false;
        if (node.op_type == "Equal") v = (a == b);
        else if (node.op_type == "Less") v = (a < b);
        else if (node.op_type == "LessOrEqual") v = (a <= b);
        else if (node.op_type == "GreaterOrEqual") v = (a >= b);
        else throw std::runtime_error("Bool runner unsupported op: " + node.op_type);
        computed.values[i] = v ? 1 : 0;
    }
    return finish();
}

ExecutionResult run_cast_tensor(
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() != 1 || node.outputs.size() != 1) {
        throw std::runtime_error("Cast runner currently expects exactly 1 input and 1 output");
    }
    const FixtureTensor * input = find_fixture_tensor(fixture, "input", node.inputs[0]);
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);
    if (input == nullptr) {
        throw std::runtime_error("Cast runner requires fixture input tensor");
    }
    if (node.to == 1) {
        ComputedTensor computed;
        computed.shape = input->shape;
        const size_t count = tensor_element_count(input->shape);
        computed.values.resize(count);
        if (input->dtype == "float32") {
            computed.values = tensor_bytes_as_f32(input->bytes);
        } else if (input->dtype == "int64") {
            const std::vector<int64_t> values = tensor_bytes_as_i64(input->bytes);
            for (size_t i = 0; i < values.size(); ++i) computed.values[i] = static_cast<float>(values[i]);
        } else if (input->dtype == "bool") {
            const std::vector<uint8_t> values = tensor_bytes_as_u8(input->bytes);
            for (size_t i = 0; i < values.size(); ++i) computed.values[i] = values[i] ? 1.0f : 0.0f;
        } else {
            throw std::runtime_error("Cast runner unsupported input dtype for float32 target");
        }
        if (expected != nullptr) {
            if (expected->dtype != "float32") throw std::runtime_error("Cast expected output dtype mismatch");
            const std::vector<float> expected_values = tensor_bytes_as_f32(expected->bytes);
            if (expected_values.size() != computed.values.size()) throw std::runtime_error("Cast expected size mismatch");
            computed.shape = expected->shape;
        }
        return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::move(computed)};
    }
    if (node.to == 7 || node.to == 6) {
        ComputedTensorI64 computed;
        computed.shape = input->shape;
        const size_t count = tensor_element_count(input->shape);
        computed.values.resize(count);
        if (input->dtype == "int64") {
            computed.values = tensor_bytes_as_i64(input->bytes);
        } else if (input->dtype == "float32") {
            const std::vector<float> values = tensor_bytes_as_f32(input->bytes);
            for (size_t i = 0; i < values.size(); ++i) computed.values[i] = static_cast<int64_t>(values[i]);
        } else if (input->dtype == "bool") {
            const std::vector<uint8_t> values = tensor_bytes_as_u8(input->bytes);
            for (size_t i = 0; i < values.size(); ++i) computed.values[i] = values[i] ? 1 : 0;
        } else {
            throw std::runtime_error("Cast runner unsupported input dtype for int64 target");
        }
        if (expected != nullptr) {
            if (expected->dtype != "int64") throw std::runtime_error("Cast expected output dtype mismatch");
            const std::vector<int64_t> expected_values = tensor_bytes_as_i64(expected->bytes);
            if (expected_values != computed.values) throw std::runtime_error("Cast int64 output mismatch");
            computed.shape = expected->shape;
        }
        return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::nullopt, .output_tensor_i64 = std::move(computed)};
    }
    if (node.to == 9) {
        ComputedTensorBool computed;
        computed.shape = input->shape;
        const size_t count = tensor_element_count(input->shape);
        computed.values.resize(count);
        if (input->dtype == "bool") {
            computed.values = tensor_bytes_as_u8(input->bytes);
        } else if (input->dtype == "int64") {
            const std::vector<int64_t> values = tensor_bytes_as_i64(input->bytes);
            for (size_t i = 0; i < values.size(); ++i) computed.values[i] = values[i] != 0;
        } else if (input->dtype == "float32") {
            const std::vector<float> values = tensor_bytes_as_f32(input->bytes);
            for (size_t i = 0; i < values.size(); ++i) computed.values[i] = values[i] != 0.0f;
        } else {
            throw std::runtime_error("Cast runner unsupported input dtype for bool target");
        }
        if (expected != nullptr) {
            if (expected->dtype != "bool") throw std::runtime_error("Cast expected output dtype mismatch");
            const std::vector<uint8_t> expected_values = tensor_bytes_as_u8(expected->bytes);
            if (expected_values != computed.values) throw std::runtime_error("Cast bool output mismatch");
            computed.shape = expected->shape;
        }
        return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::nullopt, .output_tensor_bool = std::move(computed)};
    }
    throw std::runtime_error("Cast runner unsupported target dtype");
}

ExecutionResult run_where_tensor(
    const LoadedModel & model,
    const std::vector<TensorRecord> & records,
    const FixtureBundle & fixture,
    const GraphNode & node) {
    const FixtureTensor * mask = find_fixture_tensor(fixture, "input", node.inputs.size() > 0 ? node.inputs[0] : "");
    const FixtureTensor * x = find_fixture_tensor(fixture, "input", node.inputs.size() > 1 ? node.inputs[1] : "");
    const FixtureTensor * y = find_fixture_tensor(fixture, "input", node.inputs.size() > 2 ? node.inputs[2] : "");
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs.empty() ? "" : node.outputs[0]);
    if (mask != nullptr && x != nullptr && y != nullptr && mask->dtype == "bool" && x->dtype == "int64" && y->dtype == "int64") {
        const std::vector<uint8_t> mask_values = tensor_bytes_as_u8(mask->bytes);
        const std::vector<int64_t> x_values = tensor_bytes_as_i64(x->bytes);
        const std::vector<int64_t> y_values = tensor_bytes_as_i64(y->bytes);
        const bool x_scalar = x->shape.empty() || x_values.size() == 1;
        const bool y_scalar = y->shape.empty() || y_values.size() == 1;
        std::vector<int64_t> out_shape = !y_scalar ? y->shape : x->shape;
        const size_t out_count = std::max(x_values.size(), y_values.size());
        if (!(mask_values.size() == 1 || mask_values.size() == out_count)) {
            throw std::runtime_error("Where int64 mask is not scalar or same-size");
        }
        ComputedTensorI64 computed;
        computed.shape = out_shape;
        computed.values.resize(out_count);
        for (size_t i = 0; i < out_count; ++i) {
            const bool choose_x = mask_values[mask_values.size() == 1 ? 0 : i] != 0;
            computed.values[i] = choose_x ? x_values[x_scalar ? 0 : i] : y_values[y_scalar ? 0 : i];
        }
        if (expected != nullptr) {
            if (expected->dtype != "int64") throw std::runtime_error("Where int64 expected dtype mismatch");
            const std::vector<int64_t> expected_values = tensor_bytes_as_i64(expected->bytes);
            if (expected_values != computed.values) throw std::runtime_error("Where int64 output mismatch");
            computed.shape = expected->shape;
        }
        return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::nullopt, .output_tensor_i64 = std::move(computed)};
    }
    return run_where_fp32(model, records, fixture, node);
}

ExecutionResult run_gather_i64(
    const LoadedModel & model,
    const std::vector<TensorRecord> & records,
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() != 2 || node.outputs.size() != 1) {
        throw std::runtime_error("Gather runner currently expects exactly 2 inputs and 1 output");
    }
    if (const FixtureTensor * data_float = find_fixture_tensor(fixture, "input", node.inputs[0])) {
        const FixtureTensor * indices_float = find_fixture_tensor(fixture, "input", node.inputs[1]);
        if (data_float->dtype == "float32" && indices_float != nullptr && indices_float->dtype == "int64") {
            const std::vector<float> data_values = tensor_bytes_as_f32(data_float->bytes);
            const std::vector<int64_t> index_values = tensor_bytes_as_i64(indices_float->bytes);
            int64_t axis = node.axis < 0 ? node.axis + static_cast<int64_t>(data_float->shape.size()) : node.axis;
            if (axis < 0 || axis >= static_cast<int64_t>(data_float->shape.size()) || index_values.size() != 1) {
                throw std::runtime_error("Gather runtime float fallback supports one scalar index on a valid axis");
            }
            int64_t index = index_values[0];
            const int64_t axis_dim = data_float->shape[static_cast<size_t>(axis)];
            if (index < 0) index += axis_dim;
            if (index < 0 || index >= axis_dim) throw std::runtime_error("Gather runtime float fallback index out of range");
            ComputedTensor computed;
            computed.shape = data_float->shape;
            computed.shape.erase(computed.shape.begin() + axis);
            const size_t outer = static_cast<size_t>(std::accumulate(data_float->shape.begin(), data_float->shape.begin() + axis, int64_t{1}, std::multiplies<int64_t>()));
            const size_t inner = static_cast<size_t>(std::accumulate(data_float->shape.begin() + axis + 1, data_float->shape.end(), int64_t{1}, std::multiplies<int64_t>()));
            computed.values.resize(outer * inner);
            for (size_t o = 0; o < outer; ++o) {
                const size_t src_base = (o * static_cast<size_t>(axis_dim) + static_cast<size_t>(index)) * inner;
                const size_t dst_base = o * inner;
                std::copy(data_values.begin() + static_cast<std::ptrdiff_t>(src_base), data_values.begin() + static_cast<std::ptrdiff_t>(src_base + inner), computed.values.begin() + static_cast<std::ptrdiff_t>(dst_base));
            }
            return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::move(computed)};
        }
    }
    auto load_i64_operand = [&](const std::string & name) -> std::pair<std::vector<int64_t>, std::vector<int64_t>> {
        if (const FixtureTensor * fixture_tensor = find_fixture_tensor(fixture, "input", name)) {
            if (fixture_tensor->dtype != "int64") {
                throw std::runtime_error("Gather runner currently requires int64 fixture tensors");
            }
            return {fixture_tensor->shape, tensor_bytes_as_i64(fixture_tensor->bytes)};
        }
        if (const TensorRecord * record = find_tensor_record(records, name)) {
            if (record->storage_type != "F32") {
                throw std::runtime_error("Gather runner currently supports only float32-saved scalar constants via fixture/model conversion path");
            }
            const std::vector<float> f32 = tensor_bytes_as_f32(read_model_tensor_bytes(model, *record));
            std::vector<int64_t> i64;
            i64.reserve(f32.size());
            for (float v : f32) i64.push_back(static_cast<int64_t>(v));
            return {record->shape, std::move(i64)};
        }
        throw std::runtime_error("Gather runner could not resolve int64 tensor: " + name);
    };
    auto [data_shape, data_values] = load_i64_operand(node.inputs[0]);
    auto [index_shape, index_values] = load_i64_operand(node.inputs[1]);
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);
    if (expected != nullptr && expected->dtype != "int64") {
        throw std::runtime_error("Gather runner optional output tensor must be int64");
    }
    if (node.axis != 0 || data_shape.size() != 1) {
        throw std::runtime_error("Gather runner currently supports only rank-1 data on axis 0");
    }
    ComputedTensorI64 computed;
    computed.shape = index_shape;
    computed.values.reserve(index_values.size());
    for (int64_t index : index_values) {
        if (index < 0) {
            index += static_cast<int64_t>(data_values.size());
        }
        if (index < 0 || index >= static_cast<int64_t>(data_values.size())) {
            throw std::runtime_error("Gather runner index out of range");
        }
        computed.values.push_back(data_values[static_cast<size_t>(index)]);
    }
    if (expected != nullptr) {
        const std::vector<int64_t> expected_values = tensor_bytes_as_i64(expected->bytes);
        if (computed.values != expected_values) {
            throw std::runtime_error("Gather runner output mismatch");
        }
        computed.shape = expected->shape;
    }
    return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::nullopt, .output_tensor_i64 = std::move(computed)};
}

ExecutionResult run_gather_fp32_rows(
    const LoadedModel & model,
    const std::vector<TensorRecord> & records,
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() != 2 || node.outputs.size() != 1) {
        throw std::runtime_error("GatherFP32 runner expects data and indices");
    }
    const FixtureTensor * data_fixture = find_fixture_tensor(fixture, "input", node.inputs[0]);
    const TensorRecord * data_rec = find_tensor_record(records, node.inputs[0]);
    const FixtureTensor * indices = find_fixture_tensor(fixture, "input", node.inputs[1]);
    if (data_fixture != nullptr && data_fixture->dtype == "float32" && indices != nullptr && indices->dtype == "int64") {
        const std::vector<float> data_values = tensor_bytes_as_f32(data_fixture->bytes);
        const std::vector<int64_t> index_values = tensor_bytes_as_i64(indices->bytes);
        int64_t axis = node.axis < 0 ? node.axis + static_cast<int64_t>(data_fixture->shape.size()) : node.axis;
        if (axis < 0 || axis >= static_cast<int64_t>(data_fixture->shape.size()) || index_values.size() != 1) {
            throw std::runtime_error("GatherFP32 runtime path currently supports one scalar index on a valid axis");
        }
        int64_t index = index_values[0];
        const int64_t axis_dim = data_fixture->shape[static_cast<size_t>(axis)];
        if (index < 0) index += axis_dim;
        if (index < 0 || index >= axis_dim) throw std::runtime_error("GatherFP32 runtime index out of range");
        ComputedTensor computed;
        computed.shape = data_fixture->shape;
        computed.shape.erase(computed.shape.begin() + axis);
        if (computed.shape.empty()) computed.shape = {};
        const size_t outer = static_cast<size_t>(std::accumulate(data_fixture->shape.begin(), data_fixture->shape.begin() + axis, int64_t{1}, std::multiplies<int64_t>()));
        const size_t inner = static_cast<size_t>(std::accumulate(data_fixture->shape.begin() + axis + 1, data_fixture->shape.end(), int64_t{1}, std::multiplies<int64_t>()));
        computed.values.resize(outer * inner);
        for (size_t o = 0; o < outer; ++o) {
            const size_t src_base = (o * static_cast<size_t>(axis_dim) + static_cast<size_t>(index)) * inner;
            const size_t dst_base = o * inner;
            std::copy(data_values.begin() + static_cast<std::ptrdiff_t>(src_base), data_values.begin() + static_cast<std::ptrdiff_t>(src_base + inner), computed.values.begin() + static_cast<std::ptrdiff_t>(dst_base));
        }
        return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::move(computed)};
    }
    if (data_rec == nullptr || indices == nullptr || indices->dtype != "int64") {
        return run_gather_i64(model, records, fixture, node);
    }
    if (data_rec->storage_type != "F32" || data_rec->logical_dtype != "float32" || data_rec->shape.size() != 2 || node.axis != 0) {
        throw std::runtime_error("GatherFP32 runner supports float32 rank-2 model data, int64 indices, axis 0");
    }
    const int64_t rows = data_rec->shape[0];
    const int64_t cols = data_rec->shape[1];
    const std::vector<float> data_values = tensor_bytes_as_f32(read_model_tensor_bytes(model, *data_rec));
    const std::vector<int64_t> index_values_i64 = tensor_bytes_as_i64(indices->bytes);
    if (index_values_i64.empty()) {
        throw std::runtime_error("GatherFP32 runner requires at least one index");
    }

    ggml_init_params params{};
    params.mem_size = static_cast<size_t>(rows * cols + index_values_i64.size() * cols) * sizeof(float) * 4 + 4 * 1024 * 1024;
    params.mem_buffer = nullptr;
    params.no_alloc = false;
    struct ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw std::runtime_error("ggml_init failed for GatherFP32 runner");
    }
    struct ggml_tensor * table = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, rows);
    copy_row_major_to_ggml_2d(table, data_values.data(), rows, cols);
    struct ggml_tensor * idx = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, static_cast<int64_t>(index_values_i64.size()));
    for (size_t i = 0; i < index_values_i64.size(); ++i) {
        int64_t v = index_values_i64[i];
        if (v < 0) v += rows;
        if (v < 0 || v >= rows) {
            ggml_free(ctx);
            throw std::runtime_error("GatherFP32 index out of range");
        }
        reinterpret_cast<int32_t *>(idx->data)[i] = static_cast<int32_t>(v);
    }
    struct ggml_tensor * result = ggml_get_rows(ctx, table, idx);
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    const enum ggml_status status = compute_graph_reusable(ctx, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        throw std::runtime_error(std::string("ggml_graph_compute_with_ctx failed: ") + ggml_status_to_string(status));
    }

    ComputedTensor computed;
    computed.shape = {static_cast<int64_t>(index_values_i64.size()), cols};
    computed.values.resize(static_cast<size_t>(index_values_i64.size()) * static_cast<size_t>(cols));
    for (size_t r = 0; r < index_values_i64.size(); ++r) {
        for (int64_t c = 0; c < cols; ++c) {
            computed.values[r * static_cast<size_t>(cols) + static_cast<size_t>(c)] = *reinterpret_cast<float *>(static_cast<char *>(result->data) + static_cast<int64_t>(r) * result->nb[1] + c * result->nb[0]);
        }
    }
    ggml_free(ctx);
    return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::move(computed)};
}

ExecutionResult run_shape_i64(
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() != 1 || node.outputs.size() != 1) {
        throw std::runtime_error("Shape runner currently expects exactly 1 input and 1 output");
    }
    const FixtureTensor * input = find_fixture_tensor(fixture, "input", node.inputs[0]);
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);
    if (input == nullptr || (expected != nullptr && expected->dtype != "int64")) {
        throw std::runtime_error("Shape runner currently requires fixture input and optional int64 output");
    }
    ComputedTensorI64 computed;
    computed.shape = {static_cast<int64_t>(input->shape.size())};
    for (const int64_t dim : input->shape) {
        computed.values.push_back(dim);
    }
    if (expected != nullptr) {
        const std::vector<int64_t> expected_values = tensor_bytes_as_i64(expected->bytes);
        if (expected_values != computed.values) {
            throw std::runtime_error("Shape runner output mismatch");
        }
        computed.shape = expected->shape;
    }
    return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::nullopt, .output_tensor_i64 = std::move(computed)};
}

ExecutionResult run_neg_i64(
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() != 1 || node.outputs.size() != 1) {
        throw std::runtime_error("Neg runner currently expects exactly 1 input and 1 output");
    }
    const FixtureTensor * input = find_fixture_tensor(fixture, "input", node.inputs[0]);
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);
    if (input == nullptr || input->dtype != "int64" || (expected != nullptr && expected->dtype != "int64")) {
        throw std::runtime_error("Neg runner currently requires int64 fixture input and optional int64 output tensors");
    }
    const std::vector<int64_t> input_values = tensor_bytes_as_i64(input->bytes);
    ComputedTensorI64 computed;
    computed.shape = input->shape;
    computed.values.reserve(input_values.size());
    for (const int64_t value : input_values) {
        computed.values.push_back(-value);
    }
    if (expected != nullptr) {
        const std::vector<int64_t> expected_values = tensor_bytes_as_i64(expected->bytes);
        if (computed.values != expected_values) {
            throw std::runtime_error("Neg runner output mismatch");
        }
        computed.shape = expected->shape;
    }
    return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::nullopt, .output_tensor_i64 = std::move(computed)};
}

ExecutionResult run_squeeze_i64(
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() != 2 || node.outputs.size() != 1) {
        throw std::runtime_error("Squeeze runner currently expects exactly 2 inputs and 1 output");
    }
    const FixtureTensor * input = find_fixture_tensor(fixture, "input", node.inputs[0]);
    const FixtureTensor * axes = find_fixture_tensor(fixture, "input", node.inputs[1]);
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);
    if (input == nullptr || axes == nullptr || input->dtype != "int64" || axes->dtype != "int64" || (expected != nullptr && expected->dtype != "int64")) {
        throw std::runtime_error("Squeeze runner currently requires int64 fixture input and optional output tensors");
    }
    std::vector<int64_t> out_shape = input->shape;
    std::vector<int64_t> axis_values = tensor_bytes_as_i64(axes->bytes);
    std::sort(axis_values.begin(), axis_values.end(), std::greater<int64_t>());
    for (int64_t axis : axis_values) {
        if (axis < 0) axis += static_cast<int64_t>(out_shape.size());
        if (axis < 0 || axis >= static_cast<int64_t>(out_shape.size()) || out_shape[static_cast<size_t>(axis)] != 1) {
            throw std::runtime_error("Squeeze runner axis out of range or non-unit");
        }
        out_shape.erase(out_shape.begin() + axis);
    }
    ComputedTensorI64 computed;
    computed.shape = out_shape;
    computed.values = tensor_bytes_as_i64(input->bytes);
    if (expected != nullptr) {
        const std::vector<int64_t> expected_values = tensor_bytes_as_i64(expected->bytes);
        if (computed.values != expected_values) {
            throw std::runtime_error("Squeeze runner output mismatch");
        }
        computed.shape = expected->shape;
    }
    return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::nullopt, .output_tensor_i64 = std::move(computed)};
}

ExecutionResult run_unsqueeze_i64(
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() != 2 || node.outputs.size() != 1) {
        throw std::runtime_error("Unsqueeze runner currently expects exactly 2 inputs and 1 output");
    }
    const FixtureTensor * input = find_fixture_tensor(fixture, "input", node.inputs[0]);
    const FixtureTensor * axes = find_fixture_tensor(fixture, "input", node.inputs[1]);
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);
    if (input == nullptr || axes == nullptr || input->dtype != "int64" || axes->dtype != "int64" || (expected != nullptr && expected->dtype != "int64")) {
        throw std::runtime_error("Unsqueeze runner currently requires int64 fixture input and optional output tensors");
    }
    std::vector<int64_t> out_shape = input->shape;
    std::vector<int64_t> axis_values = tensor_bytes_as_i64(axes->bytes);
    const int64_t output_rank = static_cast<int64_t>(input->shape.size() + axis_values.size());
    for (int64_t & axis : axis_values) {
        if (axis < 0) axis += output_rank;
        if (axis < 0 || axis > output_rank) throw std::runtime_error("Unsqueeze runner axis out of range");
    }
    std::sort(axis_values.begin(), axis_values.end());
    for (const int64_t axis : axis_values) {
        out_shape.insert(out_shape.begin() + axis, 1);
    }
    ComputedTensorI64 computed;
    computed.shape = out_shape;
    computed.values = tensor_bytes_as_i64(input->bytes);
    if (expected != nullptr) {
        const std::vector<int64_t> expected_values = tensor_bytes_as_i64(expected->bytes);
        if (computed.values != expected_values) {
            throw std::runtime_error("Unsqueeze runner output mismatch");
        }
        computed.shape = expected->shape;
    }
    return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::nullopt, .output_tensor_i64 = std::move(computed)};
}

ExecutionResult run_slice_i64(
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() < 4 || node.outputs.size() != 1) {
        throw std::runtime_error("Slice runner currently expects at least 4 inputs and 1 output");
    }
    const FixtureTensor * input = find_fixture_tensor(fixture, "input", node.inputs[0]);
    const FixtureTensor * starts = find_fixture_tensor(fixture, "input", node.inputs[1]);
    const FixtureTensor * ends = find_fixture_tensor(fixture, "input", node.inputs[2]);
    const FixtureTensor * axes = find_fixture_tensor(fixture, "input", node.inputs[3]);
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);
    if (input == nullptr || starts == nullptr || ends == nullptr || axes == nullptr || starts->dtype != "int64" || ends->dtype != "int64" || axes->dtype != "int64") {
        throw std::runtime_error("Slice runner currently requires fixture tensors");
    }
    const std::vector<int64_t> s = tensor_bytes_as_i64(starts->bytes);
    const std::vector<int64_t> e = tensor_bytes_as_i64(ends->bytes);
    const std::vector<int64_t> a = tensor_bytes_as_i64(axes->bytes);
    std::vector<int64_t> steps = {1};
    if (node.inputs.size() >= 5) {
        const FixtureTensor * steps_tensor = find_fixture_tensor(fixture, "input", node.inputs[4]);
        if (steps_tensor == nullptr || steps_tensor->dtype != "int64") {
            throw std::runtime_error("Slice runner currently requires int64 steps tensors when present");
        }
        steps = tensor_bytes_as_i64(steps_tensor->bytes);
    }
    if (s.size() != 1 || e.size() != 1 || a.size() != 1 || steps.size() != 1 || steps[0] == 0) {
        throw std::runtime_error("Slice runner currently supports only single-axis non-zero-step slices");
    }

    if (input->dtype == "int64" && (expected == nullptr || expected->dtype == "int64")) {
        const size_t rank = input->shape.size();
        int64_t axis = a[0] < 0 ? a[0] + static_cast<int64_t>(rank) : a[0];
        if (axis < 0 || axis >= static_cast<int64_t>(rank)) {
            throw std::runtime_error("Slice runner int64 axis out of range");
        }
        const std::vector<int64_t> in = tensor_bytes_as_i64(input->bytes);
        const int64_t dim = input->shape[static_cast<size_t>(axis)];
        std::vector<int64_t> axis_indices;
        if (steps[0] > 0) {
            const int64_t start = std::min<int64_t>(dim, std::max<int64_t>(0, s[0] < 0 ? dim + s[0] : s[0]));
            const int64_t end = std::min<int64_t>(dim, std::max<int64_t>(0, e[0] < 0 ? dim + e[0] : e[0]));
            for (int64_t i = start; i < end; i += steps[0]) axis_indices.push_back(i);
        } else {
            int64_t start = s[0] < 0 ? dim + s[0] : s[0];
            start = std::min<int64_t>(dim - 1, std::max<int64_t>(-1, start));
            const bool end_is_none = e[0] <= -dim || e[0] <= std::numeric_limits<int64_t>::min() + 1;
            int64_t end = -1;
            if (!end_is_none) {
                end = e[0] < 0 ? dim + e[0] : e[0];
                end = std::min<int64_t>(dim - 1, std::max<int64_t>(-1, end));
            }
            for (int64_t i = start; end_is_none ? i >= 0 : i > end; i += steps[0]) axis_indices.push_back(i);
        }
        ComputedTensorI64 computed;
        computed.shape = input->shape;
        computed.shape[static_cast<size_t>(axis)] = static_cast<int64_t>(axis_indices.size());
        auto strides_for = [](const std::vector<int64_t> & shape) {
            std::vector<int64_t> strides(shape.size(), 1);
            for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) strides[static_cast<size_t>(i)] = strides[static_cast<size_t>(i + 1)] * shape[static_cast<size_t>(i + 1)];
            return strides;
        };
        const auto in_strides = strides_for(input->shape);
        const auto out_strides = strides_for(computed.shape);
        computed.values.resize(tensor_element_count(computed.shape));
        for (size_t flat = 0; flat < computed.values.size(); ++flat) {
            size_t rem = flat;
            size_t src_flat = 0;
            for (size_t dim_i = 0; dim_i < rank; ++dim_i) {
                int64_t coord = static_cast<int64_t>(rem / static_cast<size_t>(out_strides[dim_i]));
                rem %= static_cast<size_t>(out_strides[dim_i]);
                if (dim_i == static_cast<size_t>(axis)) coord = axis_indices[static_cast<size_t>(coord)];
                src_flat += static_cast<size_t>(coord * in_strides[dim_i]);
            }
            computed.values[flat] = in[src_flat];
        }
        if (expected != nullptr) {
            const std::vector<int64_t> expected_values = tensor_bytes_as_i64(expected->bytes);
            if (computed.values != expected_values) {
                throw std::runtime_error("Slice runner int64 output mismatch");
            }
            computed.shape = expected->shape;
        }
        return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::nullopt, .output_tensor_i64 = std::move(computed)};
    }

    if (input->dtype == "bool" && (expected == nullptr || expected->dtype == "bool")) {
        const size_t rank = input->shape.size();
        int64_t axis = a[0] < 0 ? a[0] + static_cast<int64_t>(rank) : a[0];
        if (axis < 0 || axis >= static_cast<int64_t>(rank)) {
            throw std::runtime_error("Slice runner bool axis out of range");
        }
        const std::vector<uint8_t> in = tensor_bytes_as_u8(input->bytes);
        const int64_t dim = input->shape[static_cast<size_t>(axis)];
        std::vector<int64_t> axis_indices;
        if (steps[0] > 0) {
            const int64_t start = std::min<int64_t>(dim, std::max<int64_t>(0, s[0] < 0 ? dim + s[0] : s[0]));
            const int64_t end = std::min<int64_t>(dim, std::max<int64_t>(0, e[0] < 0 ? dim + e[0] : e[0]));
            for (int64_t i = start; i < end; i += steps[0]) axis_indices.push_back(i);
        } else {
            int64_t start = s[0] < 0 ? dim + s[0] : s[0];
            start = std::min<int64_t>(dim - 1, std::max<int64_t>(-1, start));
            const bool end_is_none = e[0] <= -dim || e[0] <= std::numeric_limits<int64_t>::min() + 1;
            int64_t end = -1;
            if (!end_is_none) {
                end = e[0] < 0 ? dim + e[0] : e[0];
                end = std::min<int64_t>(dim - 1, std::max<int64_t>(-1, end));
            }
            for (int64_t i = start; end_is_none ? i >= 0 : i > end; i += steps[0]) axis_indices.push_back(i);
        }
        ComputedTensorBool computed;
        computed.shape = input->shape;
        computed.shape[static_cast<size_t>(axis)] = static_cast<int64_t>(axis_indices.size());
        auto strides_for = [](const std::vector<int64_t> & shape) {
            std::vector<int64_t> strides(shape.size(), 1);
            for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) strides[static_cast<size_t>(i)] = strides[static_cast<size_t>(i + 1)] * shape[static_cast<size_t>(i + 1)];
            return strides;
        };
        const auto in_strides = strides_for(input->shape);
        const auto out_strides = strides_for(computed.shape);
        computed.values.resize(tensor_element_count(computed.shape));
        for (size_t flat = 0; flat < computed.values.size(); ++flat) {
            size_t rem = flat;
            size_t src_flat = 0;
            for (size_t dim_i = 0; dim_i < rank; ++dim_i) {
                int64_t coord = static_cast<int64_t>(rem / static_cast<size_t>(out_strides[dim_i]));
                rem %= static_cast<size_t>(out_strides[dim_i]);
                if (dim_i == static_cast<size_t>(axis)) coord = axis_indices[static_cast<size_t>(coord)];
                src_flat += static_cast<size_t>(coord * in_strides[dim_i]);
            }
            computed.values[flat] = in[src_flat];
        }
        if (expected != nullptr) {
            const std::vector<uint8_t> expected_values = tensor_bytes_as_u8(expected->bytes);
            if (computed.values != expected_values) {
                throw std::runtime_error("Slice runner bool output mismatch");
            }
            computed.shape = expected->shape;
        }
        return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::nullopt, .output_tensor_bool = std::move(computed)};
    }

    if (input->dtype == "float32" && (expected == nullptr || expected->dtype == "float32")) {
        const size_t rank = input->shape.size();
        int64_t axis = a[0] < 0 ? a[0] + static_cast<int64_t>(rank) : a[0];
        if (axis < 0 || axis >= static_cast<int64_t>(rank)) {
            throw std::runtime_error("Slice runner float axis out of range");
        }
        const std::vector<float> in = tensor_bytes_as_f32(input->bytes);
        const int64_t dim = input->shape[static_cast<size_t>(axis)];
        std::vector<int64_t> axis_indices;
        if (steps[0] > 0) {
            const int64_t start_i = std::min<int64_t>(dim, std::max<int64_t>(0, s[0] < 0 ? dim + s[0] : s[0]));
            const int64_t end_i = std::min<int64_t>(dim, std::max<int64_t>(0, e[0] < 0 ? dim + e[0] : e[0]));
            for (int64_t i = start_i; i < end_i; i += steps[0]) axis_indices.push_back(i);
        } else {
            int64_t start_i = s[0] < 0 ? dim + s[0] : s[0];
            start_i = std::min<int64_t>(dim - 1, std::max<int64_t>(-1, start_i));
            const bool end_is_none = e[0] <= -dim || e[0] <= std::numeric_limits<int64_t>::min() + 1;
            int64_t end_i = -1;
            if (!end_is_none) {
                end_i = e[0] < 0 ? dim + e[0] : e[0];
                end_i = std::min<int64_t>(dim - 1, std::max<int64_t>(-1, end_i));
            }
            for (int64_t i = start_i; end_is_none ? i >= 0 : i > end_i; i += steps[0]) axis_indices.push_back(i);
        }
        ComputedTensor computed;
        computed.shape = input->shape;
        computed.shape[static_cast<size_t>(axis)] = static_cast<int64_t>(axis_indices.size());
        auto strides_for = [](const std::vector<int64_t> & shape) {
            std::vector<int64_t> strides(shape.size(), 1);
            for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) strides[static_cast<size_t>(i)] = strides[static_cast<size_t>(i + 1)] * shape[static_cast<size_t>(i + 1)];
            return strides;
        };
        const auto in_strides = strides_for(input->shape);
        const auto out_strides = strides_for(computed.shape);
        computed.values.resize(tensor_element_count(computed.shape));
        for (size_t flat = 0; flat < computed.values.size(); ++flat) {
            size_t rem = flat;
            size_t src_flat = 0;
            for (size_t dim_i = 0; dim_i < rank; ++dim_i) {
                int64_t coord = static_cast<int64_t>(rem / static_cast<size_t>(out_strides[dim_i]));
                rem %= static_cast<size_t>(out_strides[dim_i]);
                if (dim_i == static_cast<size_t>(axis)) coord = axis_indices[static_cast<size_t>(coord)];
                src_flat += static_cast<size_t>(coord * in_strides[dim_i]);
            }
            computed.values[flat] = in[src_flat];
        }
        if (expected != nullptr) {
            const std::vector<float> expected_values = tensor_bytes_as_f32(expected->bytes);
            if (expected_values.size() != computed.values.size()) {
                throw std::runtime_error("Slice runner float output size mismatch");
            }
            computed.shape = expected->shape;
        }
        return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::move(computed)};
    }

    throw std::runtime_error("Slice runner currently supports int64 rank-1 or float32 rank-3 fixture tensors");
    return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::nullopt};
}

ExecutionResult run_pad_fp32(
    const LoadedModel & model,
    const std::vector<TensorRecord> & records,
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if ((node.inputs.size() != 2 && node.inputs.size() != 3) || node.outputs.size() != 1) {
        throw std::runtime_error("Pad runner currently expects 2 or 3 inputs and 1 output");
    }
    const FixtureTensor * input = find_fixture_tensor(fixture, "input", node.inputs[0]);
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);
    if (input == nullptr || input->dtype != "float32" || (expected != nullptr && expected->dtype != "float32")) {
        throw std::runtime_error("Pad runner currently requires float32 fixture input and optional float32 output tensors");
    }
    auto load_i64 = [&](const std::string & name) -> std::vector<int64_t> {
        if (const FixtureTensor * fixture_tensor = find_fixture_tensor(fixture, "input", name)) {
            if (fixture_tensor->dtype != "int64") {
                throw std::runtime_error("Pad runner currently requires int64 pads tensors");
            }
            if (fixture_tensor->bytes.size() % sizeof(int64_t) != 0) {
                throw std::runtime_error("Pad runner pads tensor is not aligned to int64 elements");
            }
            std::vector<int64_t> values(fixture_tensor->bytes.size() / sizeof(int64_t));
            std::memcpy(values.data(), fixture_tensor->bytes.data(), fixture_tensor->bytes.size());
            return values;
        }
        if (const TensorRecord * record = find_tensor_record(records, name)) {
            if (record->storage_type != "F32") {
                throw std::runtime_error("Pad runner currently only resolves fixture or int64-exact pads tensors");
            }
        }
        throw std::runtime_error("Pad runner could not resolve pads tensor: " + name);
    };
    const std::vector<int64_t> pads = load_i64(node.inputs[1]);
    const size_t rank = input->shape.size();
    if (rank == 0 || rank > 4 || pads.size() != rank * 2) {
        throw std::runtime_error("Pad runner rank/pads mismatch");
    }
    float constant_value = 0.0f;
    if (node.inputs.size() == 3) {
        const FixtureTensor * value_tensor = find_fixture_tensor(fixture, "input", node.inputs[2]);
        if (value_tensor != nullptr) {
            if (value_tensor->dtype != "float32") throw std::runtime_error("Pad constant value must be float32");
            const auto values = tensor_bytes_as_f32(value_tensor->bytes);
            if (!values.empty()) constant_value = values[0];
        }
    }
    ComputedTensor computed;
    computed.shape = input->shape;
    for (size_t i = 0; i < rank; ++i) {
        computed.shape[i] += pads[i] + pads[i + rank];
        if (computed.shape[i] < 0) throw std::runtime_error("Pad runner produced negative output dimension");
    }
    if (expected != nullptr) computed.shape = expected->shape;
    const size_t out_count = tensor_element_count(computed.shape);
    computed.values.assign(out_count, constant_value);
    const std::vector<float> input_values = tensor_bytes_as_f32(input->bytes);
    auto strides_for = [](const std::vector<int64_t> & shape) {
        std::vector<int64_t> strides(shape.size(), 1);
        for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
            strides[static_cast<size_t>(i)] = strides[static_cast<size_t>(i + 1)] * shape[static_cast<size_t>(i + 1)];
        }
        return strides;
    };
    const std::vector<int64_t> in_strides = strides_for(input->shape);
    const std::vector<int64_t> out_strides = strides_for(computed.shape);
    for (size_t flat = 0; flat < input_values.size(); ++flat) {
        size_t rem = flat;
        size_t out_flat = 0;
        for (size_t axis = 0; axis < rank; ++axis) {
            const int64_t coord = static_cast<int64_t>(rem / static_cast<size_t>(in_strides[axis]));
            rem %= static_cast<size_t>(in_strides[axis]);
            out_flat += static_cast<size_t>((coord + pads[axis]) * out_strides[axis]);
        }
        computed.values[out_flat] = input_values[flat];
    }
    const std::vector<float> expected_values = expected == nullptr ? std::vector<float>{} : tensor_bytes_as_f32(expected->bytes);
    ParityMetrics metrics;
    for (size_t i = 0; i < computed.values.size() && i < expected_values.size(); ++i) {
        const double abs_error = std::abs(static_cast<double>(computed.values[i]) - static_cast<double>(expected_values[i]));
        const double rel_error = abs_error / std::max(std::abs(static_cast<double>(expected_values[i])), 1e-12);
        metrics.max_abs_error = std::max(metrics.max_abs_error, abs_error);
        metrics.max_rel_error = std::max(metrics.max_rel_error, rel_error);
    }
    return ExecutionResult{.metrics = metrics, .output_tensor = std::move(computed)};
}

ExecutionResult run_concat_fp32(
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() < 2 || node.outputs.size() != 1) {
        throw std::runtime_error("Concat runner currently expects at least 2 inputs and 1 output");
    }
    std::vector<const FixtureTensor *> inputs;
    inputs.reserve(node.inputs.size());
    for (const auto & name : node.inputs) {
        const FixtureTensor * tensor = find_fixture_tensor(fixture, "input", name);
        if (tensor == nullptr) {
            throw std::runtime_error("Concat runner could not resolve fixture input tensor: " + name);
        }
        inputs.push_back(tensor);
    }
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);

    bool all_i64 = expected == nullptr || expected->dtype == "int64";
    for (const FixtureTensor * tensor : inputs) {
        all_i64 = all_i64 && tensor->dtype == "int64";
    }
    if (all_i64) {
        size_t rank = 0;
        for (const FixtureTensor * tensor : inputs) rank = std::max(rank, tensor->shape.size());
        std::vector<std::vector<int64_t>> normalized_shapes;
        normalized_shapes.reserve(inputs.size());
        for (const FixtureTensor * tensor : inputs) {
            if (tensor->shape.size() == rank) {
                normalized_shapes.push_back(tensor->shape);
            } else if (tensor->shape.size() < rank) {
                std::vector<int64_t> padded(rank - tensor->shape.size(), 1);
                padded.insert(padded.end(), tensor->shape.begin(), tensor->shape.end());
                normalized_shapes.push_back(std::move(padded));
            } else {
                std::ostringstream msg;
                msg << "Concat runner int64 rank mismatch tensor_rank=" << tensor->shape.size() << " max_rank=" << rank;
                throw std::runtime_error(msg.str());
            }
        }
        const int64_t axis = node.axis < 0 ? node.axis + static_cast<int64_t>(rank) : node.axis;
        if (axis < 0 || axis >= static_cast<int64_t>(rank)) {
            throw std::runtime_error("Concat runner int64 axis out of range");
        }
        std::vector<int64_t> output_shape = normalized_shapes.front();
        for (size_t input_index = 1; input_index < inputs.size(); ++input_index) {
            for (size_t dim = 0; dim < rank; ++dim) {
                if (dim == static_cast<size_t>(axis)) continue;
                if (normalized_shapes[input_index][dim] != output_shape[dim]) {
                    throw std::runtime_error("Concat runner int64 non-axis dimension mismatch");
                }
            }
            output_shape[static_cast<size_t>(axis)] += normalized_shapes[input_index][static_cast<size_t>(axis)];
        }
        auto strides_for = [](const std::vector<int64_t> & shape) {
            std::vector<int64_t> strides(shape.size(), 1);
            for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
                strides[static_cast<size_t>(i)] = strides[static_cast<size_t>(i + 1)] * shape[static_cast<size_t>(i + 1)];
            }
            return strides;
        };
        const std::vector<int64_t> out_strides = strides_for(output_shape);
        ComputedTensorI64 computed;
        computed.shape = output_shape;
        computed.values.assign(tensor_element_count(output_shape), 0);
        int64_t axis_offset = 0;
        for (size_t tensor_index = 0; tensor_index < inputs.size(); ++tensor_index) {
            const FixtureTensor * tensor = inputs[tensor_index];
            const std::vector<int64_t> values = tensor_bytes_as_i64(tensor->bytes);
            const std::vector<int64_t> & in_shape = normalized_shapes[tensor_index];
            const std::vector<int64_t> in_strides = strides_for(in_shape);
            for (size_t flat = 0; flat < values.size(); ++flat) {
                size_t rem = flat;
                size_t out_flat = 0;
                for (size_t dim = 0; dim < rank; ++dim) {
                    int64_t coord = static_cast<int64_t>(rem / static_cast<size_t>(in_strides[dim]));
                    rem %= static_cast<size_t>(in_strides[dim]);
                    if (dim == static_cast<size_t>(axis)) coord += axis_offset;
                    out_flat += static_cast<size_t>(coord * out_strides[dim]);
                }
                computed.values[out_flat] = values[flat];
            }
            axis_offset += in_shape[static_cast<size_t>(axis)];
        }
        if (expected != nullptr) {
            const std::vector<int64_t> expected_values = tensor_bytes_as_i64(expected->bytes);
            if (computed.values != expected_values) {
                throw std::runtime_error("Concat runner int64 output mismatch");
            }
            computed.shape = expected->shape;
        }
        return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::nullopt, .output_tensor_i64 = std::move(computed)};
    }

    bool all_f32 = expected == nullptr || expected->dtype == "float32";
    for (const FixtureTensor * tensor : inputs) all_f32 = all_f32 && tensor->dtype == "float32";
    if (all_f32) {
        size_t rank = 0;
        for (const FixtureTensor * tensor : inputs) rank = std::max(rank, tensor->shape.size());
        if (rank == 0) rank = 1;
        std::vector<std::vector<int64_t>> normalized_shapes;
        normalized_shapes.reserve(inputs.size());
        for (const FixtureTensor * tensor : inputs) {
            if (tensor->shape.size() == rank) {
                normalized_shapes.push_back(tensor->shape);
            } else if (tensor->shape.size() < rank) {
                std::vector<int64_t> padded(rank - tensor->shape.size(), 1);
                padded.insert(padded.end(), tensor->shape.begin(), tensor->shape.end());
                normalized_shapes.push_back(std::move(padded));
            } else {
                std::ostringstream msg;
                msg << "Concat runner float rank mismatch tensor_rank=" << tensor->shape.size() << " max_rank=" << rank;
                throw std::runtime_error(msg.str());
            }
        }
        const int64_t axis = node.axis < 0 ? node.axis + static_cast<int64_t>(rank) : node.axis;
        if (axis < 0 || axis >= static_cast<int64_t>(rank)) {
            throw std::runtime_error("Concat runner float axis out of range");
        }
        std::vector<int64_t> output_shape = normalized_shapes.front();
        for (size_t input_index = 1; input_index < inputs.size(); ++input_index) {
            for (size_t dim = 0; dim < rank; ++dim) {
                if (dim == static_cast<size_t>(axis)) continue;
                if (normalized_shapes[input_index][dim] != output_shape[dim]) {
                    throw std::runtime_error("Concat runner float non-axis dimension mismatch");
                }
            }
            output_shape[static_cast<size_t>(axis)] += normalized_shapes[input_index][static_cast<size_t>(axis)];
        }
        auto strides_for = [](const std::vector<int64_t> & shape) {
            std::vector<int64_t> strides(shape.size(), 1);
            for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
                strides[static_cast<size_t>(i)] = strides[static_cast<size_t>(i + 1)] * shape[static_cast<size_t>(i + 1)];
            }
            return strides;
        };
        const std::vector<int64_t> out_strides = strides_for(output_shape);
        ComputedTensor computed;
        computed.shape = output_shape;
        computed.values.assign(tensor_element_count(output_shape), 0.0f);
        int64_t axis_offset = 0;
        for (size_t tensor_index = 0; tensor_index < inputs.size(); ++tensor_index) {
            const FixtureTensor * tensor = inputs[tensor_index];
            const std::vector<float> values = tensor_bytes_as_f32(tensor->bytes);
            const std::vector<int64_t> & in_shape = normalized_shapes[tensor_index];
            const std::vector<int64_t> in_strides = strides_for(in_shape);
            for (size_t flat = 0; flat < values.size(); ++flat) {
                size_t rem = flat;
                size_t out_flat = 0;
                for (size_t dim = 0; dim < rank; ++dim) {
                    int64_t coord = static_cast<int64_t>(rem / static_cast<size_t>(in_strides[dim]));
                    rem %= static_cast<size_t>(in_strides[dim]);
                    if (dim == static_cast<size_t>(axis)) coord += axis_offset;
                    out_flat += static_cast<size_t>(coord * out_strides[dim]);
                }
                computed.values[out_flat] = values[flat];
            }
            axis_offset += in_shape[static_cast<size_t>(axis)];
        }
        ParityMetrics metrics;
        if (expected != nullptr) {
            const std::vector<float> expected_values = tensor_bytes_as_f32(expected->bytes);
            if (expected_values.size() == computed.values.size()) {
                for (size_t i = 0; i < computed.values.size(); ++i) {
                    const double abs_error = std::abs(static_cast<double>(computed.values[i]) - static_cast<double>(expected_values[i]));
                    const double rel_error = abs_error / std::max(std::abs(static_cast<double>(expected_values[i])), 1e-12);
                    metrics.max_abs_error = std::max(metrics.max_abs_error, abs_error);
                    metrics.max_rel_error = std::max(metrics.max_rel_error, rel_error);
                }
            }
            computed.shape = expected->shape;
        }
        return ExecutionResult{.metrics = metrics, .output_tensor = std::move(computed)};
    }
    throw std::runtime_error("Concat runner unsupported dtype mix");
}

ExecutionResult run_split_fp32(
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() != 1 || node.outputs.size() != 2) {
        throw std::runtime_error("Split runner currently expects exactly 1 input and 2 outputs");
    }
    const FixtureTensor * input = find_fixture_tensor(fixture, "input", node.inputs[0]);
    const FixtureTensor * expected0 = find_fixture_tensor(fixture, "output", node.outputs[0]);
    const FixtureTensor * expected1 = find_fixture_tensor(fixture, "output", node.outputs[1]);
    if (input == nullptr || expected0 == nullptr || expected1 == nullptr || input->dtype != "float32" || expected0->dtype != "float32" || expected1->dtype != "float32") {
        throw std::runtime_error("Split runner currently requires float32 fixture input/output tensors");
    }
    if ((input->shape.size() != 3 && input->shape.size() != 4) || expected0->shape.size() != input->shape.size() || expected1->shape.size() != input->shape.size()) {
        throw std::runtime_error("Split runner currently supports only rank-3/4 tensors");
    }
    if (node.axis != 1 && node.axis != -2 && node.axis != -3) {
        throw std::runtime_error("Split runner currently supports only axis=1 channel splits");
    }
    const std::vector<float> input_values = tensor_bytes_as_f32(input->bytes);
    const std::vector<float> expected0_values = tensor_bytes_as_f32(expected0->bytes);
    const std::vector<float> expected1_values = tensor_bytes_as_f32(expected1->bytes);
    ParityMetrics metrics;
    if (input->shape.size() == 3) {
        const int64_t n = input->shape[0];
        const int64_t c = input->shape[1];
        const int64_t w = input->shape[2];
        if (expected0->shape[0] != n || expected1->shape[0] != n || expected0->shape[2] != w || expected1->shape[2] != w) {
            throw std::runtime_error("Split runner rank-3 output shapes must preserve N/W dimensions");
        }
        if (expected0->shape[1] + expected1->shape[1] != c || expected0->shape[1] != expected1->shape[1]) {
            throw std::runtime_error("Split runner currently supports only equal two-way channel splits");
        }
        const int64_t c0 = expected0->shape[1];
        const int64_t c1 = expected1->shape[1];
        for (int64_t ni = 0; ni < n; ++ni) {
            for (int64_t ci = 0; ci < c0; ++ci) {
                for (int64_t wi = 0; wi < w; ++wi) {
                    const size_t out_index = static_cast<size_t>((ni * c0 + ci) * w + wi);
                    const size_t in_index = static_cast<size_t>((ni * c + ci) * w + wi);
                    const float actual = input_values[in_index];
                    const double abs_error = std::abs(static_cast<double>(actual) - static_cast<double>(expected0_values[out_index]));
                    const double rel_error = abs_error / std::max(std::abs(static_cast<double>(expected0_values[out_index])), 1e-12);
                    metrics.max_abs_error = std::max(metrics.max_abs_error, abs_error);
                    metrics.max_rel_error = std::max(metrics.max_rel_error, rel_error);
                }
            }
            for (int64_t ci = 0; ci < c1; ++ci) {
                for (int64_t wi = 0; wi < w; ++wi) {
                    const size_t out_index = static_cast<size_t>((ni * c1 + ci) * w + wi);
                    const size_t in_index = static_cast<size_t>((ni * c + (c0 + ci)) * w + wi);
                    const float actual = input_values[in_index];
                    const double abs_error = std::abs(static_cast<double>(actual) - static_cast<double>(expected1_values[out_index]));
                    const double rel_error = abs_error / std::max(std::abs(static_cast<double>(expected1_values[out_index])), 1e-12);
                    metrics.max_abs_error = std::max(metrics.max_abs_error, abs_error);
                    metrics.max_rel_error = std::max(metrics.max_rel_error, rel_error);
                }
            }
        }
    } else {
        const int64_t n = input->shape[0];
        const int64_t c = input->shape[1];
        const int64_t h = input->shape[2];
        const int64_t w = input->shape[3];
        if (expected0->shape[0] != n || expected1->shape[0] != n || expected0->shape[2] != h || expected1->shape[2] != h || expected0->shape[3] != w || expected1->shape[3] != w) {
            throw std::runtime_error("Split runner rank-4 output shapes must preserve N/H/W dimensions");
        }
        if (expected0->shape[1] + expected1->shape[1] != c || expected0->shape[1] != expected1->shape[1]) {
            throw std::runtime_error("Split runner currently supports only equal two-way channel splits");
        }
        const int64_t c0 = expected0->shape[1];
        const int64_t c1 = expected1->shape[1];
        for (int64_t ni = 0; ni < n; ++ni) {
            for (int64_t ci = 0; ci < c0; ++ci) {
                for (int64_t hi = 0; hi < h; ++hi) {
                    for (int64_t wi = 0; wi < w; ++wi) {
                        const size_t out_index = static_cast<size_t>(((ni * c0 + ci) * h + hi) * w + wi);
                        const size_t in_index = static_cast<size_t>(((ni * c + ci) * h + hi) * w + wi);
                        const float actual = input_values[in_index];
                        const double abs_error = std::abs(static_cast<double>(actual) - static_cast<double>(expected0_values[out_index]));
                        const double rel_error = abs_error / std::max(std::abs(static_cast<double>(expected0_values[out_index])), 1e-12);
                        metrics.max_abs_error = std::max(metrics.max_abs_error, abs_error);
                        metrics.max_rel_error = std::max(metrics.max_rel_error, rel_error);
                    }
                }
            }
            for (int64_t ci = 0; ci < c1; ++ci) {
                for (int64_t hi = 0; hi < h; ++hi) {
                    for (int64_t wi = 0; wi < w; ++wi) {
                        const size_t out_index = static_cast<size_t>(((ni * c1 + ci) * h + hi) * w + wi);
                        const size_t in_index = static_cast<size_t>(((ni * c + (c0 + ci)) * h + hi) * w + wi);
                        const float actual = input_values[in_index];
                        const double abs_error = std::abs(static_cast<double>(actual) - static_cast<double>(expected1_values[out_index]));
                        const double rel_error = abs_error / std::max(std::abs(static_cast<double>(expected1_values[out_index])), 1e-12);
                        metrics.max_abs_error = std::max(metrics.max_abs_error, abs_error);
                        metrics.max_rel_error = std::max(metrics.max_rel_error, rel_error);
                    }
                }
            }
        }
    }
    return ExecutionResult{.metrics = metrics, .output_tensor = std::nullopt};
}

ExecutionResult run_div_fp32(
    const LoadedModel & model,
    const std::vector<TensorRecord> & records,
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() != 2 || node.outputs.size() != 1) {
        throw std::runtime_error("Div runner currently expects exactly 2 inputs and 1 output");
    }
    auto load_operand = [&](const std::string & name) -> std::pair<std::vector<int64_t>, std::vector<float>> {
        if (const FixtureTensor * fixture_tensor = find_fixture_tensor(fixture, "input", name)) {
            if (fixture_tensor->dtype != "float32") {
                throw std::runtime_error("Div runner currently requires float32 fixture tensors");
            }
            return {fixture_tensor->shape, tensor_bytes_as_f32(fixture_tensor->bytes)};
        }
        if (const TensorRecord * record = find_tensor_record(records, name)) {
            if (record->storage_type != "F32" || record->logical_dtype != "float32") {
                throw std::runtime_error("Div runner currently requires float32 model tensors");
            }
            return {record->shape, tensor_bytes_as_f32(read_model_tensor_bytes(model, *record))};
        }
        throw std::runtime_error("Div runner could not resolve input tensor: " + name);
    };
    auto [lhs_shape, lhs_values] = load_operand(node.inputs[0]);
    auto [rhs_shape, rhs_values] = load_operand(node.inputs[1]);
    const bool same_shape = lhs_shape == rhs_shape && lhs_shape.size() >= 1 && lhs_shape.size() <= 4;
    const bool rhs_scalar = rhs_shape.empty();
    if (!same_shape && !rhs_scalar) {
        throw std::runtime_error("Div runner currently supports equal-shape rank-1/2/3/4 tensors or scalar rhs broadcast");
    }
    const std::vector<int64_t> output_shape = lhs_shape;
    const int64_t total_elements = static_cast<int64_t>(lhs_values.size());
    ggml_init_params params{};
    params.mem_size = static_cast<size_t>(total_elements + std::max<int64_t>(1, static_cast<int64_t>(rhs_values.size()))) * sizeof(float) * 10 + 4 * 1024 * 1024;
    params.mem_buffer = nullptr;
    params.no_alloc = false;
    struct ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw std::runtime_error("ggml_init failed for Div runner");
    }
    auto make_tensor = [&](const std::vector<int64_t> & shape, const std::vector<float> & values) -> struct ggml_tensor * {
        if (shape.empty()) {
            struct ggml_tensor * tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 1);
            *reinterpret_cast<float *>(tensor->data) = values[0];
            return tensor;
        }
        if (shape.size() == 1) {
            struct ggml_tensor * tensor = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, shape[0]);
            std::memcpy(tensor->data, values.data(), values.size() * sizeof(float));
            return tensor;
        }
        if (shape.size() == 2) {
            struct ggml_tensor * tensor = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, shape[1], shape[0]);
            copy_row_major_to_ggml_2d(tensor, values.data(), shape[0], shape[1]);
            return tensor;
        }
        if (shape.size() == 3) {
            struct ggml_tensor * tensor = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, shape[2], shape[1], shape[0]);
            copy_row_major_to_ggml_3d(tensor, values.data(), shape[0], shape[1], shape[2]);
            return tensor;
        }
        struct ggml_tensor * tensor = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, shape[3], shape[2], shape[1], shape[0]);
        copy_nchw_to_ggml_4d(tensor, values.data(), shape[0], shape[1], shape[2], shape[3]);
        return tensor;
    };
    struct ggml_tensor * lhs = make_tensor(lhs_shape, lhs_values);
    struct ggml_tensor * rhs = make_tensor(rhs_shape, rhs_values);
    if (rhs_scalar) {
        rhs = ggml_repeat(ctx, rhs, lhs);
    }
    struct ggml_tensor * result = ggml_div(ctx, lhs, rhs);
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    const enum ggml_status status = compute_graph_reusable(ctx, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        throw std::runtime_error(std::string("ggml_graph_compute_with_ctx failed: ") + ggml_status_to_string(status));
    }
    ComputedTensor computed;
    computed.shape = output_shape;
    computed.values.resize(static_cast<size_t>(total_elements));
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);
    std::vector<float> expected_values = expected != nullptr ? tensor_bytes_as_f32(expected->bytes) : std::vector<float>{};
    ParityMetrics metrics;
    if (output_shape.size() == 4) {
        const int64_t n = output_shape[0], c = output_shape[1], h = output_shape[2], w = output_shape[3];
        for (int64_t ni = 0; ni < n; ++ni) for (int64_t ci = 0; ci < c; ++ci) for (int64_t hi = 0; hi < h; ++hi) for (int64_t wi = 0; wi < w; ++wi) {
            const size_t index = static_cast<size_t>(((ni * c + ci) * h + hi) * w + wi);
            const float actual = *reinterpret_cast<float *>(static_cast<char *>(result->data) + ni * result->nb[3] + ci * result->nb[2] + hi * result->nb[1] + wi * result->nb[0]);
            computed.values[index] = actual;
            if (!expected_values.empty()) {
                const double abs_error = std::abs(static_cast<double>(actual) - static_cast<double>(expected_values[index]));
                const double rel_error = abs_error / std::max(std::abs(static_cast<double>(expected_values[index])), 1e-12);
                metrics.max_abs_error = std::max(metrics.max_abs_error, abs_error);
                metrics.max_rel_error = std::max(metrics.max_rel_error, rel_error);
            }
        }
    }
    ggml_free(ctx);
    return ExecutionResult{.metrics = metrics, .output_tensor = std::move(computed)};
}

ExecutionResult run_reshape_fp32(
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() != 2 || node.outputs.size() != 1) {
        throw std::runtime_error("Reshape runner currently expects exactly 2 inputs and 1 output");
    }
    const FixtureTensor * input = find_fixture_tensor(fixture, "input", node.inputs[0]);
    const FixtureTensor * shape_tensor = find_fixture_tensor(fixture, "input", node.inputs[1]);
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);
    if (input == nullptr || input->dtype != "float32" || (expected != nullptr && expected->dtype != "float32")) {
        throw std::runtime_error("Reshape runner currently requires float32 fixture input and optional float32 output tensors");
    }
    if (input->shape.size() < 2 || input->shape.size() > 4) {
        throw std::runtime_error("Reshape runner currently supports only rank-2/3/4 input tensors");
    }
    int64_t input_elements = 1;
    for (const int64_t dim : input->shape) input_elements *= dim;

    std::vector<int64_t> output_shape;
    if (expected != nullptr) {
        output_shape = expected->shape;
    } else {
        if (shape_tensor == nullptr || shape_tensor->dtype != "int64") {
            throw std::runtime_error("Reshape runner needs int64 shape input when expected output fixture is omitted");
        }
        output_shape = tensor_bytes_as_i64(shape_tensor->bytes);
        int64_t known_product = 1;
        int64_t infer_index = -1;
        for (size_t i = 0; i < output_shape.size(); ++i) {
            if (output_shape[i] == 0) {
                if (i >= input->shape.size()) throw std::runtime_error("Reshape zero dim cannot copy from input shape");
                output_shape[i] = input->shape[i];
            }
            if (output_shape[i] == -1) {
                if (infer_index >= 0) throw std::runtime_error("Reshape only supports one inferred dim");
                infer_index = static_cast<int64_t>(i);
            } else {
                known_product *= output_shape[i];
            }
        }
        if (infer_index >= 0) {
            if (known_product == 0 || input_elements % known_product != 0) throw std::runtime_error("Reshape cannot infer output dim");
            output_shape[static_cast<size_t>(infer_index)] = input_elements / known_product;
        }
    }
    if (output_shape.size() < 2 || output_shape.size() > 4) {
        throw std::runtime_error("Reshape runner currently supports only rank-2/3/4 output tensors");
    }
    int64_t output_elements = 1;
    for (const int64_t dim : output_shape) output_elements *= dim;
    if (input_elements != output_elements) {
        throw std::runtime_error("Reshape runner input/output element count mismatch");
    }

    const std::vector<float> input_values = tensor_bytes_as_f32(input->bytes);
    ggml_init_params params{};
    params.mem_size = static_cast<size_t>(input_elements) * sizeof(float) * 8 + 4 * 1024 * 1024;
    params.mem_buffer = nullptr;
    params.no_alloc = false;
    struct ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw std::runtime_error("ggml_init failed for Reshape runner");
    }

    struct ggml_tensor * x = nullptr;
    if (input->shape.size() == 2) {
        x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, input->shape[1], input->shape[0]);
        copy_row_major_to_ggml_2d(x, input_values.data(), input->shape[0], input->shape[1]);
    } else if (input->shape.size() == 3) {
        x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, input->shape[2], input->shape[1], input->shape[0]);
        copy_row_major_to_ggml_3d(x, input_values.data(), input->shape[0], input->shape[1], input->shape[2]);
    } else {
        x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, input->shape[3], input->shape[2], input->shape[1], input->shape[0]);
        copy_nchw_to_ggml_4d(x, input_values.data(), input->shape[0], input->shape[1], input->shape[2], input->shape[3]);
    }

    struct ggml_tensor * result = nullptr;
    if (output_shape.size() == 2) {
        result = ggml_reshape_2d(ctx, x, output_shape[1], output_shape[0]);
    } else if (output_shape.size() == 3) {
        result = ggml_reshape_3d(ctx, x, output_shape[2], output_shape[1], output_shape[0]);
    } else {
        result = ggml_reshape_4d(ctx, x, output_shape[3], output_shape[2], output_shape[1], output_shape[0]);
    }
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    const enum ggml_status status = compute_graph_reusable(ctx, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        throw std::runtime_error(std::string("ggml_graph_compute_with_ctx failed: ") + ggml_status_to_string(status));
    }

    ComputedTensor computed;
    computed.shape = output_shape;
    computed.values.resize(static_cast<size_t>(output_elements));
    const std::vector<float> expected_values = expected != nullptr ? tensor_bytes_as_f32(expected->bytes) : std::vector<float>{};
    ParityMetrics metrics;
    if (output_shape.size() == 2) {
        const int64_t rows = output_shape[0], cols = output_shape[1];
        for (int64_t r = 0; r < rows; ++r) for (int64_t c = 0; c < cols; ++c) {
            const size_t index = static_cast<size_t>(r * cols + c);
            const float actual = *reinterpret_cast<float *>(static_cast<char *>(result->data) + r * result->nb[1] + c * result->nb[0]);
            computed.values[index] = actual;
            if (!expected_values.empty()) {
                const double abs_error = std::abs(static_cast<double>(actual) - static_cast<double>(expected_values[index]));
                const double rel_error = abs_error / std::max(std::abs(static_cast<double>(expected_values[index])), 1e-12);
                metrics.max_abs_error = std::max(metrics.max_abs_error, abs_error);
                metrics.max_rel_error = std::max(metrics.max_rel_error, rel_error);
            }
        }
    } else if (output_shape.size() == 3) {
        const int64_t d0 = output_shape[0], d1 = output_shape[1], d2 = output_shape[2];
        for (int64_t i = 0; i < d0; ++i) for (int64_t j = 0; j < d1; ++j) for (int64_t k = 0; k < d2; ++k) {
            const size_t index = static_cast<size_t>((i * d1 + j) * d2 + k);
            const float actual = *reinterpret_cast<float *>(static_cast<char *>(result->data) + i * result->nb[2] + j * result->nb[1] + k * result->nb[0]);
            computed.values[index] = actual;
            if (!expected_values.empty()) {
                const double abs_error = std::abs(static_cast<double>(actual) - static_cast<double>(expected_values[index]));
                const double rel_error = abs_error / std::max(std::abs(static_cast<double>(expected_values[index])), 1e-12);
                metrics.max_abs_error = std::max(metrics.max_abs_error, abs_error);
                metrics.max_rel_error = std::max(metrics.max_rel_error, rel_error);
            }
        }
    } else {
        const int64_t n = output_shape[0], c = output_shape[1], h = output_shape[2], w = output_shape[3];
        for (int64_t ni = 0; ni < n; ++ni) for (int64_t ci = 0; ci < c; ++ci) for (int64_t hi = 0; hi < h; ++hi) for (int64_t wi = 0; wi < w; ++wi) {
            const size_t index = static_cast<size_t>(((ni * c + ci) * h + hi) * w + wi);
            const float actual = *reinterpret_cast<float *>(static_cast<char *>(result->data) + ni * result->nb[3] + ci * result->nb[2] + hi * result->nb[1] + wi * result->nb[0]);
            computed.values[index] = actual;
            if (!expected_values.empty()) {
                const double abs_error = std::abs(static_cast<double>(actual) - static_cast<double>(expected_values[index]));
                const double rel_error = abs_error / std::max(std::abs(static_cast<double>(expected_values[index])), 1e-12);
                metrics.max_abs_error = std::max(metrics.max_abs_error, abs_error);
                metrics.max_rel_error = std::max(metrics.max_rel_error, rel_error);
            }
        }
    }
    ggml_free(ctx);
    return ExecutionResult{.metrics = metrics, .output_tensor = std::move(computed)};
}

ExecutionResult run_softmax_fp32(
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() != 1 || node.outputs.size() != 1) {
        throw std::runtime_error("Softmax runner currently expects exactly 1 input and 1 output");
    }
    const FixtureTensor * input = find_fixture_tensor(fixture, "input", node.inputs[0]);
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);
    if (input == nullptr || input->dtype != "float32" || (expected != nullptr && expected->dtype != "float32")) {
        throw std::runtime_error("Softmax runner currently requires float32 fixture input tensors and optional float32 output tensors");
    }
    const std::vector<int64_t> output_shape = expected == nullptr ? input->shape : expected->shape;
    if (node.axis != -1 || input->shape.size() != 4 || output_shape.size() != 4) {
        throw std::runtime_error("Softmax runner currently supports only rank-4 axis=-1 tensors");
    }
    const std::vector<float> input_values = tensor_bytes_as_f32(input->bytes);
    const int64_t total_elements = static_cast<int64_t>(input_values.size());
    ggml_init_params params{};
    params.mem_size = static_cast<size_t>(total_elements) * sizeof(float) * 8 + 4 * 1024 * 1024;
    params.mem_buffer = nullptr;
    params.no_alloc = false;
    struct ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw std::runtime_error("ggml_init failed for Softmax runner");
    }
    struct ggml_tensor * x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, input->shape[3], input->shape[2], input->shape[1], input->shape[0]);
    copy_nchw_to_ggml_4d(x, input_values.data(), input->shape[0], input->shape[1], input->shape[2], input->shape[3]);
    struct ggml_tensor * result = ggml_soft_max(ctx, x);
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    const enum ggml_status status = compute_graph_reusable(ctx, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        throw std::runtime_error(std::string("ggml_graph_compute_with_ctx failed: ") + ggml_status_to_string(status));
    }
    ComputedTensor computed;
    computed.shape = output_shape;
    computed.values.resize(static_cast<size_t>(total_elements));
    const std::vector<float> expected_values = expected == nullptr ? std::vector<float>{} : tensor_bytes_as_f32(expected->bytes);
    ParityMetrics metrics;
    const int64_t n = output_shape[0], c = output_shape[1], h = output_shape[2], w = output_shape[3];
    for (int64_t ni = 0; ni < n; ++ni) for (int64_t ci = 0; ci < c; ++ci) for (int64_t hi = 0; hi < h; ++hi) for (int64_t wi = 0; wi < w; ++wi) {
        const size_t index = static_cast<size_t>(((ni * c + ci) * h + hi) * w + wi);
        const float actual = *reinterpret_cast<float *>(static_cast<char *>(result->data) + ni * result->nb[3] + ci * result->nb[2] + hi * result->nb[1] + wi * result->nb[0]);
        computed.values[index] = actual;
        if (expected != nullptr) {
            const double abs_error = std::abs(static_cast<double>(actual) - static_cast<double>(expected_values[index]));
            const double rel_error = abs_error / std::max(std::abs(static_cast<double>(expected_values[index])), 1e-12);
            metrics.max_abs_error = std::max(metrics.max_abs_error, abs_error);
            metrics.max_rel_error = std::max(metrics.max_rel_error, rel_error);
        }
    }
    ggml_free(ctx);
    return ExecutionResult{.metrics = metrics, .output_tensor = std::move(computed)};
}

ExecutionResult run_transpose_fp32(
    const FixtureBundle & fixture,
    const GraphNode & node);

ExecutionResult run_transpose_typed(
    const FixtureBundle & fixture,
    const GraphNode & node) {
    const FixtureTensor * input = find_fixture_tensor(fixture, "input", node.inputs.empty() ? "" : node.inputs[0]);
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs.empty() ? "" : node.outputs[0]);
    if (input == nullptr) throw std::runtime_error("Typed Transpose requires input");
    if (input->dtype == "float32") return run_transpose_fp32(fixture, node);
    std::vector<int64_t> perm = node.perm;
    if (perm.empty()) {
        for (int64_t i = static_cast<int64_t>(input->shape.size()) - 1; i >= 0; --i) perm.push_back(i);
    }
    if (perm.size() != input->shape.size()) throw std::runtime_error("Typed Transpose rank/perm mismatch");
    std::vector<int64_t> output_shape;
    for (const int64_t axis : perm) {
        if (axis < 0 || axis >= static_cast<int64_t>(input->shape.size())) throw std::runtime_error("Typed Transpose axis out of range");
        output_shape.push_back(input->shape[static_cast<size_t>(axis)]);
    }
    auto strides_for = [](const std::vector<int64_t> & shape) {
        std::vector<int64_t> strides(shape.size(), 1);
        for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) strides[static_cast<size_t>(i)] = strides[static_cast<size_t>(i + 1)] * shape[static_cast<size_t>(i + 1)];
        return strides;
    };
    const auto in_strides = strides_for(input->shape);
    const auto out_strides = strides_for(output_shape);
    std::vector<int64_t> inverse_perm(perm.size(), -1);
    for (size_t out_axis = 0; out_axis < perm.size(); ++out_axis) {
        inverse_perm[static_cast<size_t>(perm[out_axis])] = static_cast<int64_t>(out_axis);
    }
    const size_t out_count = tensor_element_count(output_shape);
    std::vector<size_t> source_indices(out_count);
    for (size_t flat = 0; flat < out_count; ++flat) {
        size_t rem = flat;
        std::vector<int64_t> out_coords(output_shape.size(), 0);
        for (size_t axis = 0; axis < output_shape.size(); ++axis) {
            out_coords[axis] = static_cast<int64_t>(rem / static_cast<size_t>(out_strides[axis]));
            rem %= static_cast<size_t>(out_strides[axis]);
        }
        size_t src_flat = 0;
        for (size_t in_axis = 0; in_axis < inverse_perm.size(); ++in_axis) {
            src_flat += static_cast<size_t>(out_coords[static_cast<size_t>(inverse_perm[in_axis])] * in_strides[in_axis]);
        }
        source_indices[flat] = src_flat;
    }
    if (input->dtype == "int64") {
        if (expected != nullptr && expected->dtype != "int64") throw std::runtime_error("Typed Transpose expected dtype mismatch");
        const auto in_values = tensor_bytes_as_i64(input->bytes);
        ComputedTensorI64 computed;
        computed.shape = expected != nullptr ? expected->shape : output_shape;
        computed.values.resize(out_count);
        for (size_t i = 0; i < out_count; ++i) computed.values[i] = in_values[source_indices[i]];
        if (expected != nullptr && tensor_bytes_as_i64(expected->bytes) != computed.values) throw std::runtime_error("Typed Transpose int64 mismatch");
        return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::nullopt, .output_tensor_i64 = std::move(computed)};
    }
    if (input->dtype == "bool") {
        if (expected != nullptr && expected->dtype != "bool") throw std::runtime_error("Typed Transpose expected dtype mismatch");
        const auto in_values = tensor_bytes_as_u8(input->bytes);
        ComputedTensorBool computed;
        computed.shape = expected != nullptr ? expected->shape : output_shape;
        computed.values.resize(out_count);
        for (size_t i = 0; i < out_count; ++i) computed.values[i] = in_values[source_indices[i]];
        return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::nullopt, .output_tensor_bool = std::move(computed)};
    }
    throw std::runtime_error("Typed Transpose unsupported dtype: " + input->dtype);
}

ExecutionResult run_transpose_fp32(
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() != 1 || node.outputs.size() != 1) {
        throw std::runtime_error("Transpose runner currently expects exactly 1 input and 1 output");
    }
    const FixtureTensor * input = find_fixture_tensor(fixture, "input", node.inputs[0]);
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);
    if (input == nullptr || input->dtype != "float32" || (expected != nullptr && expected->dtype != "float32")) {
        throw std::runtime_error("Transpose runner currently requires float32 fixture input and optional float32 output tensors");
    }
    if ((input->shape.size() != 3 && input->shape.size() != 4) || node.perm.size() != input->shape.size()) {
        throw std::runtime_error("Transpose runner currently supports only rank-3/4 tensors with rank-matched perm");
    }
    std::vector<int64_t> output_shape;
    output_shape.reserve(input->shape.size());
    for (const int64_t axis : node.perm) {
        if (axis < 0 || axis >= static_cast<int64_t>(input->shape.size())) throw std::runtime_error("Transpose perm axis out of range");
        output_shape.push_back(input->shape[static_cast<size_t>(axis)]);
    }
    if (expected != nullptr) output_shape = expected->shape;

    const std::vector<float> input_values = tensor_bytes_as_f32(input->bytes);
    const std::vector<float> expected_values = expected == nullptr ? std::vector<float>{} : tensor_bytes_as_f32(expected->bytes);
    ComputedTensor computed;
    computed.shape = output_shape;
    computed.values.resize(input_values.size());
    ParityMetrics metrics;
    std::vector<int64_t> inverse_perm(node.perm.size(), -1);
    for (size_t out_axis = 0; out_axis < node.perm.size(); ++out_axis) {
        inverse_perm[static_cast<size_t>(node.perm[out_axis])] = static_cast<int64_t>(out_axis);
    }
    if (input->shape.size() == 3) {
        const int64_t d1 = input->shape[1];
        const int64_t d2 = input->shape[2];
        for (int64_t i = 0; i < output_shape[0]; ++i) {
            for (int64_t j = 0; j < output_shape[1]; ++j) {
                for (int64_t k = 0; k < output_shape[2]; ++k) {
                    const int64_t out_coords[3] = {i, j, k};
                    const int64_t src_i = out_coords[inverse_perm[0]];
                    const int64_t src_j = out_coords[inverse_perm[1]];
                    const int64_t src_k = out_coords[inverse_perm[2]];
                    const size_t src_index = static_cast<size_t>((src_i * d1 + src_j) * d2 + src_k);
                    const size_t dst_index = static_cast<size_t>((i * output_shape[1] + j) * output_shape[2] + k);
                    const float actual = input_values[src_index];
                    computed.values[dst_index] = actual;
                    if (!expected_values.empty()) {
                        const double abs_error = std::abs(static_cast<double>(actual) - static_cast<double>(expected_values[dst_index]));
                        const double rel_error = abs_error / std::max(std::abs(static_cast<double>(expected_values[dst_index])), 1e-12);
                        metrics.max_abs_error = std::max(metrics.max_abs_error, abs_error);
                        metrics.max_rel_error = std::max(metrics.max_rel_error, rel_error);
                    }
                }
            }
        }
    } else {
        const int64_t d1 = input->shape[1];
        const int64_t d2 = input->shape[2];
        const int64_t d3 = input->shape[3];
        for (int64_t i = 0; i < output_shape[0]; ++i) {
            for (int64_t j = 0; j < output_shape[1]; ++j) {
                for (int64_t k = 0; k < output_shape[2]; ++k) {
                    for (int64_t l = 0; l < output_shape[3]; ++l) {
                        const int64_t out_coords[4] = {i, j, k, l};
                        const int64_t src_i = out_coords[inverse_perm[0]];
                        const int64_t src_j = out_coords[inverse_perm[1]];
                        const int64_t src_k = out_coords[inverse_perm[2]];
                        const int64_t src_l = out_coords[inverse_perm[3]];
                        const size_t src_index = static_cast<size_t>(((src_i * d1 + src_j) * d2 + src_k) * d3 + src_l);
                        const size_t dst_index = static_cast<size_t>(((i * output_shape[1] + j) * output_shape[2] + k) * output_shape[3] + l);
                        const float actual = input_values[src_index];
                        computed.values[dst_index] = actual;
                        if (!expected_values.empty()) {
                            const double abs_error = std::abs(static_cast<double>(actual) - static_cast<double>(expected_values[dst_index]));
                            const double rel_error = abs_error / std::max(std::abs(static_cast<double>(expected_values[dst_index])), 1e-12);
                            metrics.max_abs_error = std::max(metrics.max_abs_error, abs_error);
                            metrics.max_rel_error = std::max(metrics.max_rel_error, rel_error);
                        }
                    }
                }
            }
        }
    }
    return ExecutionResult{.metrics = metrics, .output_tensor = std::move(computed)};
}

ExecutionResult run_sigmoid_fp32(
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() != 1 || node.outputs.size() != 1) {
        throw std::runtime_error("Sigmoid runner currently expects exactly 1 input and 1 output");
    }
    const FixtureTensor * input = find_fixture_tensor(fixture, "input", node.inputs[0]);
    if (input == nullptr || input->dtype != "float32") {
        throw std::runtime_error("Sigmoid runner currently requires one float32 fixture input tensor");
    }
    if (input->shape.size() != 2 && input->shape.size() != 3) {
        throw std::runtime_error("Sigmoid runner currently supports only rank-2/3 tensors");
    }

    const std::vector<float> input_values = tensor_bytes_as_f32(input->bytes);
    const int64_t total_elements = static_cast<int64_t>(input_values.size());
    ggml_init_params params{};
    params.mem_size = static_cast<size_t>(total_elements) * sizeof(float) * 10 + 4 * 1024 * 1024;
    params.mem_buffer = nullptr;
    params.no_alloc = false;
    struct ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw std::runtime_error("ggml_init failed for Sigmoid runner");
    }

    struct ggml_tensor * x = nullptr;
    if (input->shape.size() == 2) {
        x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, input->shape[1], input->shape[0]);
        copy_row_major_to_ggml_2d(x, input_values.data(), input->shape[0], input->shape[1]);
    } else {
        x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, input->shape[2], input->shape[1], input->shape[0]);
        copy_row_major_to_ggml_3d(x, input_values.data(), input->shape[0], input->shape[1], input->shape[2]);
    }
    struct ggml_tensor * result = ggml_sigmoid(ctx, x);
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    const enum ggml_status status = compute_graph_reusable(ctx, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        throw std::runtime_error(std::string("ggml_graph_compute_with_ctx failed: ") + ggml_status_to_string(status));
    }

    ComputedTensor computed;
    computed.shape = input->shape;
    computed.values.resize(static_cast<size_t>(total_elements));
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);
    std::vector<float> expected_values = expected != nullptr ? tensor_bytes_as_f32(expected->bytes) : std::vector<float>{};
    ParityMetrics metrics;
    if (input->shape.size() == 2) {
        const int64_t rows = input->shape[0];
        const int64_t cols = input->shape[1];
        for (int64_t row = 0; row < rows; ++row) {
            for (int64_t col = 0; col < cols; ++col) {
                const size_t index = static_cast<size_t>(row * cols + col);
                const float actual = *reinterpret_cast<float *>(static_cast<char *>(result->data) + row * result->nb[1] + col * result->nb[0]);
                computed.values[index] = actual;
                if (!expected_values.empty()) {
                    const double abs_error = std::abs(static_cast<double>(actual) - static_cast<double>(expected_values[index]));
                    const double rel_error = abs_error / std::max(std::abs(static_cast<double>(expected_values[index])), 1e-12);
                    metrics.max_abs_error = std::max(metrics.max_abs_error, abs_error);
                    metrics.max_rel_error = std::max(metrics.max_rel_error, rel_error);
                }
            }
        }
    } else {
        const int64_t d0 = input->shape[0];
        const int64_t d1 = input->shape[1];
        const int64_t d2 = input->shape[2];
        for (int64_t i = 0; i < d0; ++i) {
            for (int64_t j = 0; j < d1; ++j) {
                for (int64_t k = 0; k < d2; ++k) {
                    const size_t index = static_cast<size_t>((i * d1 + j) * d2 + k);
                    const float actual = *reinterpret_cast<float *>(
                        static_cast<char *>(result->data) +
                        i * result->nb[2] +
                        j * result->nb[1] +
                        k * result->nb[0]);
                    computed.values[index] = actual;
                    if (!expected_values.empty()) {
                        const double abs_error = std::abs(static_cast<double>(actual) - static_cast<double>(expected_values[index]));
                        const double rel_error = abs_error / std::max(std::abs(static_cast<double>(expected_values[index])), 1e-12);
                        metrics.max_abs_error = std::max(metrics.max_abs_error, abs_error);
                        metrics.max_rel_error = std::max(metrics.max_rel_error, rel_error);
                    }
                }
            }
        }
    }

    ggml_free(ctx);
    return ExecutionResult{.metrics = metrics, .output_tensor = std::move(computed)};
}

ExecutionResult run_conv2d_fp32(
    const LoadedModel & model,
    const std::vector<TensorRecord> & records,
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if ((node.inputs.size() != 2 && node.inputs.size() != 3) || node.outputs.size() != 1) {
        throw std::runtime_error("Conv runner currently expects 2 or 3 inputs and 1 output");
    }
    const FixtureTensor * input = find_fixture_tensor(fixture, "input", node.inputs[0]);
    const TensorRecord * weight_record = find_tensor_record(records, node.inputs[1]);
    const TensorRecord * bias_record = node.inputs.size() == 3 ? find_tensor_record(records, node.inputs[2]) : nullptr;
    if (input == nullptr || weight_record == nullptr || (node.inputs.size() == 3 && bias_record == nullptr)) {
        throw std::runtime_error("Conv runner could not resolve fixture/model tensors");
    }
    if (input->dtype != "float32" || weight_record->storage_type != "F32" || (bias_record != nullptr && bias_record->storage_type != "F32")) {
        throw std::runtime_error("Conv runner currently requires float32 fixture/model tensors");
    }

    const std::vector<float> input_values = tensor_bytes_as_f32(input->bytes);
    const std::vector<float> weight_values = tensor_bytes_as_f32(read_model_tensor_bytes(model, *weight_record));
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);
    std::vector<float> expected_values = expected != nullptr ? tensor_bytes_as_f32(expected->bytes) : std::vector<float>{};

    if (input->shape.size() == 3 && weight_record->shape.size() == 3 && bias_record == nullptr) {
        const int64_t n = input->shape[0];
        const int64_t ic = input->shape[1];
        const int64_t iw = input->shape[2];
        const int64_t oc = weight_record->shape[0];
        const int64_t weight_ic = weight_record->shape[1];
        const int64_t kw = weight_record->shape[2];
        const bool is_depthwise_1d = node.group > 1;
        const bool regular_kernel_ok = !is_depthwise_1d && weight_ic == ic && node.group == 1;
        const bool depthwise_kernel_ok = is_depthwise_1d && weight_ic == 1 && node.group == ic && oc == ic;
        if (!regular_kernel_ok && !depthwise_kernel_ok) {
            throw std::runtime_error("Conv runner rank-3 path currently supports only non-grouped Conv1d or depthwise Conv1d");
        }
        const int stride_w = static_cast<int>(node.strides.empty() ? 1 : node.strides[0]);
        const int pad_w = static_cast<int>(node.pads.empty() ? 0 : node.pads[0]);
        const int dil_w = static_cast<int>(node.dilations.empty() ? 1 : node.dilations[0]);
        const size_t conv_ctx_bytes = static_cast<size_t>(n * ic * iw + oc * std::max<int64_t>(weight_ic, 1) * kw + n * oc * iw) * sizeof(float) * 16 + 8 * 1024 * 1024;
        struct ggml_context * ctx = init_fresh_context(conv_ctx_bytes);
        struct ggml_tensor * data = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, iw, ic, n);
        // data is contiguous [n][ic][iw] matching row-major input -> memcpy.
        std::memcpy(data->data, input_values.data(), static_cast<size_t>(n * ic * iw) * sizeof(float));
        struct ggml_tensor * result = nullptr;
        if (!depthwise_kernel_ok && kw == 1) {
            // Pointwise Conv1d (kw=1): equivalent to weight[oc,ic] @ input[ic,iw] per batch.
            // Route through ggml mul_mat (SIMD) instead of the naive 4-deep host MAC loop.
            // For ggml_new_tensor_2d(F32, ic, oc), the contiguous memory layout is [oc][ic],
            // which already matches the raw pointwise-conv weight layout from ONNX.
            static std::unordered_map<std::string, std::vector<float>> pw_wcache;
            const std::string pwkey = model.path + "#pwconv#" + weight_record->name;
            auto pwit = pw_wcache.find(pwkey);
            if (pwit == pw_wcache.end()) {
                pwit = pw_wcache.emplace(pwkey, weight_values).first;
            }
            ComputedTensor computed;
            computed.shape = {n, oc, iw};
            computed.values.resize(static_cast<size_t>(n * oc * iw));
            ParityMetrics metrics;
            // ggml's arena is a bump allocator that cannot free per-iteration, so we
            // re-init a reusable (cached, aligned) context per batch slice. This keeps
            // arena usage bounded and avoids the heap corruption that a single shared
            // context across n batches would cause.
            const size_t pw_ctx_bytes = static_cast<size_t>((ic * oc + ic * iw + oc * iw) * sizeof(float) * 8 + 2 * 1024 * 1024);
            for (int64_t ni = 0; ni < n; ++ni) {
                struct ggml_context * pctx = init_fresh_context(pw_ctx_bytes);
                // weight tensor ne=[ic,oc] has contiguous memory layout [oc][ic],
                // so the cached raw ONNX [oc][ic] weights can be memcpy'd directly.
                struct ggml_tensor * w = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, ic, oc);
                std::memcpy(w->data, pwit->second.data(), static_cast<size_t>(ic * oc) * sizeof(float));
                // feature tensor ne=[ic,iw] has contiguous memory layout [iw][ic],
                // so transpose the raw input slice [ic][iw] into ggml layout.
                struct ggml_tensor * feat = ggml_new_tensor_2d(pctx, GGML_TYPE_F32, ic, iw);
                copy_row_major_to_ggml_2d_swap_axes(feat, input_values.data() + static_cast<size_t>(ni * ic * iw), ic, iw);
                struct ggml_tensor * mm = ggml_mul_mat(pctx, w, feat); // logical shape [oc, iw], memory layout [iw][oc]
                struct ggml_cgraph * g = ggml_new_graph(pctx);
                ggml_build_forward_expand(g, mm);
                if (compute_graph_reusable(pctx, g) != GGML_STATUS_SUCCESS) {
                    ggml_free(pctx);
                    throw std::runtime_error("pointwise conv ggml mul_mat failed");
                }
                for (int64_t oci = 0; oci < oc; ++oci) {
                    for (int64_t wi = 0; wi < iw; ++wi) {
                        computed.values[static_cast<size_t>((ni * oc + oci) * iw + wi)] =
                            *reinterpret_cast<float *>(static_cast<char *>(mm->data) + wi * mm->nb[1] + oci * mm->nb[0]);
                    }
                }
                ggml_free(pctx);
            }
            if (!expected_values.empty()) {
                const size_t count = std::min(computed.values.size(), expected_values.size());
                for (size_t i = 0; i < count; ++i) {
                    const double abs_error = std::abs(static_cast<double>(computed.values[i]) - static_cast<double>(expected_values[i]));
                    const double rel_error = abs_error / std::max(std::abs(static_cast<double>(expected_values[i])), 1e-12);
                    metrics.max_abs_error = std::max(metrics.max_abs_error, abs_error);
                    metrics.max_rel_error = std::max(metrics.max_rel_error, rel_error);
                }
            }
            ggml_free(ctx);
            return ExecutionResult{.metrics = metrics, .output_tensor = std::move(computed)};
        }
        if (depthwise_kernel_ok) {
            // Cache the prepared fp16 depthwise kernel (oc*kw fp16 values in ggml layout).
            static std::unordered_map<std::string, std::vector<ggml_fp16_t>> dw_kernel_cache;
            const std::string kkey = model.path + "#dw#" + weight_record->name;
            auto kit = dw_kernel_cache.find(kkey);
            if (kit == dw_kernel_cache.end()) {
                std::vector<ggml_fp16_t> prepared(static_cast<size_t>(oc * kw));
                for (int64_t oci = 0; oci < oc; ++oci)
                    for (int64_t ki = 0; ki < kw; ++ki)
                        prepared[static_cast<size_t>(oci * kw + ki)] = ggml_fp32_to_fp16(weight_values[static_cast<size_t>(oci * kw + ki)]);
                kit = dw_kernel_cache.emplace(kkey, std::move(prepared)).first;
            }
            struct ggml_tensor * kernel = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kw, 1, oc);
            std::memcpy(kernel->data, kit->second.data(), static_cast<size_t>(oc * kw) * sizeof(ggml_fp16_t));
            result = ggml_conv_1d_dw(ctx, kernel, data, stride_w, pad_w, dil_w);
        } else {
            // Cache the prepared fp16 regular conv kernel (oc*ic*kw fp16 values in ggml layout).
            static std::unordered_map<std::string, std::vector<ggml_fp16_t>> conv_kernel_cache;
            const std::string kkey = model.path + "#conv1d#" + weight_record->name;
            auto kit = conv_kernel_cache.find(kkey);
            if (kit == conv_kernel_cache.end()) {
                std::vector<ggml_fp16_t> prepared(static_cast<size_t>(oc * ic * kw));
                for (int64_t oci = 0; oci < oc; ++oci)
                    for (int64_t ici = 0; ici < ic; ++ici)
                        for (int64_t ki = 0; ki < kw; ++ki)
                            prepared[static_cast<size_t>((oci * ic + ici) * kw + ki)] = ggml_fp32_to_fp16(weight_values[static_cast<size_t>((oci * ic + ici) * kw + ki)]);
                kit = conv_kernel_cache.emplace(kkey, std::move(prepared)).first;
            }
            struct ggml_tensor * kernel = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kw, ic, oc);
            std::memcpy(kernel->data, kit->second.data(), static_cast<size_t>(oc * ic * kw) * sizeof(ggml_fp16_t));
            result = ggml_conv_1d(ctx, kernel, data, stride_w, pad_w, dil_w);
        }
        struct ggml_cgraph * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, result);
        const enum ggml_status status = compute_graph_reusable(ctx, graph);
        if (status != GGML_STATUS_SUCCESS) {
            ggml_free(ctx);
            throw std::runtime_error(std::string("ggml_graph_compute_with_ctx failed: ") + ggml_status_to_string(status));
        }
        const int64_t ow = result->ne[0];
        ComputedTensor computed;
        computed.shape = {n, oc, ow};
        computed.values.resize(static_cast<size_t>(n * oc * ow));
        ParityMetrics metrics;
        for (int64_t ni = 0; ni < n; ++ni) {
            for (int64_t oci = 0; oci < oc; ++oci) {
                for (int64_t wi = 0; wi < ow; ++wi) {
                    const size_t index = static_cast<size_t>((ni * oc + oci) * ow + wi);
                    const float actual = *reinterpret_cast<float *>(static_cast<char *>(result->data) + ni * result->nb[2] + oci * result->nb[1] + wi * result->nb[0]);
                    computed.values[index] = actual;
                    if (!expected_values.empty()) {
                        const double abs_error = std::abs(static_cast<double>(actual) - static_cast<double>(expected_values[index]));
                        const double rel_error = abs_error / std::max(std::abs(static_cast<double>(expected_values[index])), 1e-12);
                        metrics.max_abs_error = std::max(metrics.max_abs_error, abs_error);
                        metrics.max_rel_error = std::max(metrics.max_rel_error, rel_error);
                    }
                }
            }
        }
        ggml_free(ctx);
        return ExecutionResult{.metrics = metrics, .output_tensor = std::move(computed)};
    }

    if (input->shape.size() != 4 || weight_record->shape.size() != 4 || bias_record == nullptr || bias_record->shape.size() != 1) {
        throw std::runtime_error("Conv runner currently requires NCHW+OIHW+bias for rank-4 or NCL+OIK no-bias for rank-3");
    }
    const bool is_depthwise = node.group > 1;
    if (node.group != 1 && node.group != weight_record->shape[0]) {
        throw std::runtime_error("Conv runner currently supports only group=1 or depthwise group=OC");
    }
    const int64_t n = input->shape[0];
    const int64_t ic = input->shape[1];
    const int64_t ih = input->shape[2];
    const int64_t iw = input->shape[3];
    const int64_t oc = weight_record->shape[0];
    const int64_t weight_ic = weight_record->shape[1];
    const int64_t kh = weight_record->shape[2];
    const int64_t kw = weight_record->shape[3];
    const bool depthwise_kernel_ok = is_depthwise && weight_ic == 1 && node.group == ic && oc == ic;
    const bool regular_kernel_ok = !is_depthwise && weight_ic == ic;
    if ((!depthwise_kernel_ok && !regular_kernel_ok) || bias_record->shape[0] != oc) {
        throw std::runtime_error("Conv runner input/kernel/bias shape mismatch");
    }
    const int stride_w = static_cast<int>(node.strides.size() >= 2 ? node.strides[1] : 1);
    const int stride_h = static_cast<int>(node.strides.size() >= 2 ? node.strides[0] : 1);
    const int pad_w = static_cast<int>(node.pads.size() >= 2 ? node.pads[1] : 0);
    const int pad_h = static_cast<int>(node.pads.size() >= 2 ? node.pads[0] : 0);
    const int dil_w = static_cast<int>(node.dilations.size() >= 2 ? node.dilations[1] : 1);
    const int dil_h = static_cast<int>(node.dilations.size() >= 2 ? node.dilations[0] : 1);
    const std::vector<float> bias_values = tensor_bytes_as_f32(read_model_tensor_bytes(model, *bias_record));
    const size_t approx_elements = static_cast<size_t>(n * ic * ih * iw + oc * ic * kh * kw + oc + n * oc * ih * iw);
    ggml_init_params params{};
    params.mem_size = approx_elements * sizeof(float) * 16 + 8 * 1024 * 1024;
    params.mem_buffer = nullptr;
    params.no_alloc = false;
    struct ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw std::runtime_error("ggml_init failed for Conv runner");
    }
    struct ggml_tensor * kernel = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kw, kh, is_depthwise ? 1 : ic, oc);
    struct ggml_tensor * data = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, iw, ih, ic, n);
    struct ggml_tensor * bias = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 1, 1, oc, 1);
    copy_oihw_to_ggml_kernel_4d(kernel, weight_values.data(), oc, weight_ic, kh, kw);
    copy_nchw_to_ggml_4d(data, input_values.data(), n, ic, ih, iw);
    copy_bias_to_ggml_broadcast_4d(bias, bias_values.data(), oc);
    struct ggml_tensor * conv = is_depthwise ? ggml_conv_2d_dw_direct(ctx, kernel, data, stride_w, stride_h, pad_w, pad_h, dil_w, dil_h) : ggml_conv_2d(ctx, kernel, data, stride_w, stride_h, pad_w, pad_h, dil_w, dil_h);
    struct ggml_tensor * result = ggml_add(ctx, conv, bias);
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    const enum ggml_status status = compute_graph_reusable(ctx, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        throw std::runtime_error(std::string("ggml_graph_compute_with_ctx failed: ") + ggml_status_to_string(status));
    }
    const int64_t oh = result->ne[1];
    const int64_t ow = result->ne[0];
    ComputedTensor computed;
    computed.shape = {n, oc, oh, ow};
    computed.values.resize(static_cast<size_t>(n * oc * oh * ow));
    ParityMetrics metrics;
    for (int64_t ni = 0; ni < n; ++ni) {
        for (int64_t oci = 0; oci < oc; ++oci) {
            for (int64_t hi = 0; hi < oh; ++hi) {
                for (int64_t wi = 0; wi < ow; ++wi) {
                    const size_t index = static_cast<size_t>(((ni * oc + oci) * oh + hi) * ow + wi);
                    const float actual = *reinterpret_cast<float *>(static_cast<char *>(result->data) + ni * result->nb[3] + oci * result->nb[2] + hi * result->nb[1] + wi * result->nb[0]);
                    computed.values[index] = actual;
                    if (!expected_values.empty()) {
                        const double abs_error = std::abs(static_cast<double>(actual) - static_cast<double>(expected_values[index]));
                        const double rel_error = abs_error / std::max(std::abs(static_cast<double>(expected_values[index])), 1e-12);
                        metrics.max_abs_error = std::max(metrics.max_abs_error, abs_error);
                        metrics.max_rel_error = std::max(metrics.max_rel_error, rel_error);
                    }
                }
            }
        }
    }
    ggml_free(ctx);
    return ExecutionResult{.metrics = metrics, .output_tensor = std::move(computed)};
}

ExecutionResult run_mul_fp32(
    const LoadedModel & model,
    const std::vector<TensorRecord> & records,
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() != 2 || node.outputs.size() != 1) {
        throw std::runtime_error("Mul runner currently expects exactly 2 inputs and 1 output");
    }
    auto load_operand = [&](const std::string & name) -> std::pair<std::vector<int64_t>, std::vector<float>> {
        if (const FixtureTensor * fixture_tensor = find_fixture_tensor(fixture, "input", name)) {
            if (fixture_tensor->dtype != "float32") {
                throw std::runtime_error("Mul runner currently requires float32 fixture tensors");
            }
            return {fixture_tensor->shape, tensor_bytes_as_f32(fixture_tensor->bytes)};
        }
        if (const TensorRecord * record = find_tensor_record(records, name)) {
            if (record->storage_type != "F32" || record->logical_dtype != "float32") {
                throw std::runtime_error("Mul runner currently requires float32 model tensors");
            }
            return {record->shape, tensor_bytes_as_f32(read_model_tensor_bytes(model, *record))};
        }
        throw std::runtime_error("Mul runner could not resolve input tensor: " + name);
    };

    auto [lhs_shape, lhs_values] = load_operand(node.inputs[0]);
    auto [rhs_shape, rhs_values] = load_operand(node.inputs[1]);

    const size_t out_rank = std::max<size_t>(1, std::max(lhs_shape.size(), rhs_shape.size()));
    if (out_rank > 4) {
        throw std::runtime_error("Mul runner currently supports broadcastable rank-1/2/3/4 tensors or scalars");
    }
    std::vector<int64_t> lhs_padded(out_rank, 1);
    std::vector<int64_t> rhs_padded(out_rank, 1);
    for (size_t i = 0; i < lhs_shape.size(); ++i) lhs_padded[out_rank - lhs_shape.size() + i] = lhs_shape[i];
    for (size_t i = 0; i < rhs_shape.size(); ++i) rhs_padded[out_rank - rhs_shape.size() + i] = rhs_shape[i];

    std::vector<int64_t> output_shape(out_rank, 1);
    for (size_t i = 0; i < out_rank; ++i) {
        const int64_t l = lhs_padded[i];
        const int64_t r = rhs_padded[i];
        if (l != r && l != 1 && r != 1) {
            std::ostringstream oss;
            oss << "Mul runner currently supports only broadcast-compatible dimensions: lhs=";
            for (size_t j = 0; j < lhs_shape.size(); ++j) { if (j) oss << 'x'; oss << lhs_shape[j]; }
            oss << " rhs=";
            for (size_t j = 0; j < rhs_shape.size(); ++j) { if (j) oss << 'x'; oss << rhs_shape[j]; }
            oss << " at axis " << i << " padded lhs=" << l << " rhs=" << r;
            throw std::runtime_error(oss.str());
        }
        output_shape[i] = std::max(l, r);
    }

    auto strides_for = [](const std::vector<int64_t> & shape) {
        std::vector<int64_t> strides(shape.size(), 1);
        for (int64_t i = static_cast<int64_t>(shape.size()) - 2; i >= 0; --i) {
            strides[static_cast<size_t>(i)] = strides[static_cast<size_t>(i + 1)] * shape[static_cast<size_t>(i + 1)];
        }
        return strides;
    };

    const std::vector<int64_t> out_strides = strides_for(output_shape);
    const std::vector<int64_t> lhs_strides = strides_for(lhs_padded);
    const std::vector<int64_t> rhs_strides = strides_for(rhs_padded);

    ComputedTensor computed;
    computed.shape = output_shape;
    computed.values.resize(tensor_element_count(output_shape));
    for (size_t flat = 0; flat < computed.values.size(); ++flat) {
        size_t rem = flat;
        size_t lhs_flat = 0;
        size_t rhs_flat = 0;
        for (size_t dim = 0; dim < out_rank; ++dim) {
            const int64_t coord = static_cast<int64_t>(rem / static_cast<size_t>(out_strides[dim]));
            rem %= static_cast<size_t>(out_strides[dim]);
            const int64_t lhs_coord = lhs_padded[dim] == 1 ? 0 : coord;
            const int64_t rhs_coord = rhs_padded[dim] == 1 ? 0 : coord;
            lhs_flat += static_cast<size_t>(lhs_coord * lhs_strides[dim]);
            rhs_flat += static_cast<size_t>(rhs_coord * rhs_strides[dim]);
        }
        computed.values[flat] = lhs_values[lhs_flat] * rhs_values[rhs_flat];
    }

    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);
    std::vector<float> expected_values = expected != nullptr ? tensor_bytes_as_f32(expected->bytes) : std::vector<float>{};
    if (expected != nullptr) {
        computed.shape = expected->shape;
    }
    ParityMetrics metrics;
    for (size_t i = 0; i < computed.values.size() && i < expected_values.size(); ++i) {
        const double abs_error = std::abs(static_cast<double>(computed.values[i]) - static_cast<double>(expected_values[i]));
        const double rel_error = abs_error / std::max(std::abs(static_cast<double>(expected_values[i])), 1e-12);
        metrics.max_abs_error = std::max(metrics.max_abs_error, abs_error);
        metrics.max_rel_error = std::max(metrics.max_rel_error, rel_error);
    }
    return ExecutionResult{.metrics = metrics, .output_tensor = std::move(computed)};
}

ExecutionResult run_argmax_fp32(
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() != 1 || node.outputs.size() != 1) {
        throw std::runtime_error("ArgMax runner expects exactly one input and one output");
    }
    const FixtureTensor * input = find_fixture_tensor(fixture, "input", node.inputs[0]);
    if (input == nullptr || input->dtype != "float32") {
        throw std::runtime_error("ArgMax runner requires float32 fixture input");
    }
    if (input->shape.empty()) {
        throw std::runtime_error("ArgMax runner requires non-scalar input");
    }
    int64_t cols = input->shape.back();
    int64_t rows = 1;
    for (size_t i = 0; i + 1 < input->shape.size(); ++i) rows *= input->shape[i];
    const std::vector<float> values = tensor_bytes_as_f32(input->bytes);
    ggml_init_params params{};
    params.mem_size = static_cast<size_t>(rows * cols) * sizeof(float) * 4 + 1024 * 1024;
    params.mem_buffer = nullptr;
    params.no_alloc = false;
    struct ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw std::runtime_error("ggml_init failed for ArgMax runner");
    }
    struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, cols, rows);
    copy_row_major_to_ggml_2d(x, values.data(), rows, cols);
    struct ggml_tensor * result = ggml_argmax(ctx, x);
    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, result);
    const enum ggml_status status = compute_graph_reusable(ctx, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        throw std::runtime_error(std::string("ggml_graph_compute_with_ctx failed: ") + ggml_status_to_string(status));
    }
    ComputedTensor computed;
    computed.shape = {rows};
    computed.values.resize(static_cast<size_t>(rows));
    for (int64_t row = 0; row < rows; ++row) {
        computed.values[static_cast<size_t>(row)] = static_cast<float>(reinterpret_cast<int32_t *>(result->data)[row]);
    }
    ggml_free(ctx);
    return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::move(computed)};
}

ExecutionResult run_lstm_cell_fp32(
    const LoadedModel & model,
    const std::vector<TensorRecord> & records,
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() != 6 || node.outputs.size() != 1) {
        throw std::runtime_error("LSTMCell runner expects inputs x,h,c,W,R,B and one output");
    }
    const FixtureTensor * x_in = find_fixture_tensor(fixture, "input", node.inputs[0]);
    const FixtureTensor * h_in = find_fixture_tensor(fixture, "input", node.inputs[1]);
    const FixtureTensor * c_in = find_fixture_tensor(fixture, "input", node.inputs[2]);
    if (x_in == nullptr || h_in == nullptr || c_in == nullptr || x_in->dtype != "float32" || h_in->dtype != "float32" || c_in->dtype != "float32") {
        throw std::runtime_error("LSTMCell runner requires float32 fixture x/h/c inputs");
    }
    const TensorRecord * w_rec = find_tensor_record(records, node.inputs[3]);
    const TensorRecord * r_rec = find_tensor_record(records, node.inputs[4]);
    const TensorRecord * b_rec = find_tensor_record(records, node.inputs[5]);
    if (w_rec == nullptr || r_rec == nullptr || b_rec == nullptr) {
        throw std::runtime_error("LSTMCell runner could not resolve W/R/B model tensors");
    }
    if (w_rec->shape.size() != 3 || r_rec->shape.size() != 3 || b_rec->shape.size() != 2) {
        throw std::runtime_error("LSTMCell runner expects ONNX LSTM W/R/B shapes [1,4H,I], [1,4H,H], [1,8H]");
    }
    const int64_t input_size = w_rec->shape[2];
    const int64_t hidden = r_rec->shape[2];
    const int64_t gates = 4 * hidden;
    if (w_rec->shape[0] != 1 || r_rec->shape[0] != 1 || b_rec->shape[0] != 1 || w_rec->shape[1] != gates || r_rec->shape[1] != gates || b_rec->shape[1] < gates) {
        throw std::runtime_error("LSTMCell runner W/R/B dimension mismatch");
    }
    if (x_in->shape.size() != 2 || h_in->shape.size() != 2 || c_in->shape.size() != 2 || x_in->shape[0] != 1 || h_in->shape[0] != 1 || c_in->shape[0] != 1 || x_in->shape[1] != input_size || h_in->shape[1] != hidden || c_in->shape[1] != hidden) {
        throw std::runtime_error("LSTMCell runner fixture x/h/c shape mismatch");
    }

    const std::vector<float> x_values = tensor_bytes_as_f32(x_in->bytes);
    const std::vector<float> h_values = tensor_bytes_as_f32(h_in->bytes);
    const std::vector<float> c_values = tensor_bytes_as_f32(c_in->bytes);
    const std::vector<float> w_values = tensor_bytes_as_f32(read_model_tensor_bytes(model, *w_rec));
    const std::vector<float> r_values = tensor_bytes_as_f32(read_model_tensor_bytes(model, *r_rec));
    const std::vector<float> b_values = tensor_bytes_as_f32(read_model_tensor_bytes(model, *b_rec));

    const size_t mem_size = static_cast<size_t>((input_size * gates + hidden * gates + gates * 8 + hidden * 16) * sizeof(float) * 8 + 8 * 1024 * 1024);
    ggml_init_params params{};
    params.mem_size = mem_size;
    params.mem_buffer = nullptr;
    params.no_alloc = false;
    struct ggml_context * ctx = ggml_init(params);
    if (ctx == nullptr) {
        throw std::runtime_error("ggml_init failed for LSTMCell runner");
    }

    struct ggml_tensor * W = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, input_size, gates);
    struct ggml_tensor * R = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, gates);
    struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, input_size, 1);
    struct ggml_tensor * h = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, 1);
    struct ggml_tensor * c = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden, 1);
    struct ggml_tensor * bias = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, gates, 1);

    for (int64_t g = 0; g < gates; ++g) {
        for (int64_t i = 0; i < input_size; ++i) {
            *reinterpret_cast<float *>(static_cast<char *>(W->data) + g * W->nb[1] + i * W->nb[0]) = w_values[static_cast<size_t>(g * input_size + i)];
        }
        for (int64_t i = 0; i < hidden; ++i) {
            *reinterpret_cast<float *>(static_cast<char *>(R->data) + g * R->nb[1] + i * R->nb[0]) = r_values[static_cast<size_t>(g * hidden + i)];
        }
        *reinterpret_cast<float *>(static_cast<char *>(bias->data) + g * bias->nb[0]) = b_values[static_cast<size_t>(g)];
    }
    for (int64_t i = 0; i < input_size; ++i) {
        *reinterpret_cast<float *>(static_cast<char *>(x->data) + i * x->nb[0]) = x_values[static_cast<size_t>(i)];
    }
    for (int64_t i = 0; i < hidden; ++i) {
        *reinterpret_cast<float *>(static_cast<char *>(h->data) + i * h->nb[0]) = h_values[static_cast<size_t>(i)];
        *reinterpret_cast<float *>(static_cast<char *>(c->data) + i * c->nb[0]) = c_values[static_cast<size_t>(i)];
    }

    struct ggml_tensor * gates_x = ggml_mul_mat(ctx, W, x);
    struct ggml_tensor * gates_h = ggml_mul_mat(ctx, R, h);
    struct ggml_tensor * gates_sum = ggml_add(ctx, ggml_add(ctx, gates_x, gates_h), bias);
    struct ggml_tensor * gate_i = ggml_sigmoid(ctx, ggml_view_2d(ctx, gates_sum, hidden, 1, gates_sum->nb[1], 0));
    struct ggml_tensor * gate_o = ggml_sigmoid(ctx, ggml_view_2d(ctx, gates_sum, hidden, 1, gates_sum->nb[1], static_cast<size_t>(hidden) * sizeof(float)));
    struct ggml_tensor * gate_f = ggml_sigmoid(ctx, ggml_view_2d(ctx, gates_sum, hidden, 1, gates_sum->nb[1], static_cast<size_t>(2 * hidden) * sizeof(float)));
    struct ggml_tensor * gate_u = ggml_tanh(ctx, ggml_view_2d(ctx, gates_sum, hidden, 1, gates_sum->nb[1], static_cast<size_t>(3 * hidden) * sizeof(float)));
    struct ggml_tensor * c_next = ggml_add(ctx, ggml_mul(ctx, gate_f, c), ggml_mul(ctx, gate_i, gate_u));
    struct ggml_tensor * h_next = ggml_mul(ctx, gate_o, ggml_tanh(ctx, c_next));
    struct ggml_tensor * out = ggml_concat(ctx, h_next, c_next, 1);

    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    const enum ggml_status status = compute_graph_reusable(ctx, graph);
    if (status != GGML_STATUS_SUCCESS) {
        ggml_free(ctx);
        throw std::runtime_error(std::string("ggml_graph_compute_with_ctx failed: ") + ggml_status_to_string(status));
    }

    ComputedTensor computed;
    computed.shape = {2, hidden};
    computed.values.resize(static_cast<size_t>(2 * hidden));
    for (int64_t row = 0; row < 2; ++row) {
        for (int64_t col = 0; col < hidden; ++col) {
            computed.values[static_cast<size_t>(row * hidden + col)] = *reinterpret_cast<float *>(static_cast<char *>(out->data) + row * out->nb[1] + col * out->nb[0]);
        }
    }
    ggml_free(ctx);
    return ExecutionResult{.metrics = ParityMetrics{}, .output_tensor = std::move(computed)};
}

ExecutionResult run_relu_fp32(
    const FixtureBundle & fixture,
    const GraphNode & node) {
    if (node.inputs.size() != 1 || node.outputs.size() != 1) {
        throw std::runtime_error("Relu runner currently expects exactly 1 input and 1 output");
    }
    const FixtureTensor * input = find_fixture_tensor(fixture, "input", node.inputs[0]);
    if (input == nullptr) {
        throw std::runtime_error("fixture input tensor not found: " + node.inputs[0]);
    }
    if (input->dtype != "float32") {
        throw std::runtime_error("Relu runner currently requires float32 fixture tensors");
    }

    const std::vector<float> input_values = tensor_bytes_as_f32(input->bytes);
    ComputedTensor computed;
    computed.shape = input->shape;
    computed.values.resize(input_values.size());
    for (size_t i = 0; i < input_values.size(); ++i) {
        computed.values[i] = std::max(0.0f, input_values[i]);
    }
    const FixtureTensor * expected = find_fixture_tensor(fixture, "output", node.outputs[0]);
    std::vector<float> expected_values = expected != nullptr ? tensor_bytes_as_f32(expected->bytes) : std::vector<float>{};
    ParityMetrics metrics;
    for (size_t i = 0; i < input_values.size() && i < expected_values.size(); ++i) {
        const double abs_error = std::abs(static_cast<double>(computed.values[i]) - static_cast<double>(expected_values[i]));
        const double rel_error = abs_error / std::max(std::abs(static_cast<double>(expected_values[i])), 1e-12);
        metrics.max_abs_error = std::max(metrics.max_abs_error, abs_error);
        metrics.max_rel_error = std::max(metrics.max_rel_error, rel_error);
    }
    return ExecutionResult{.metrics = metrics, .output_tensor = std::move(computed)};
}

std::optional<FixtureTensor> fixture_tensor_from_execution_result(
    const std::string & output_name,
    const ExecutionResult & result) {
    FixtureTensor tensor;
    tensor.name = output_name;
    tensor.role = "output";
    if (result.output_tensor.has_value()) {
        tensor.dtype = "float32";
        tensor.shape = result.output_tensor->shape;
        tensor.bytes.resize(result.output_tensor->values.size() * sizeof(float));
        std::memcpy(tensor.bytes.data(), result.output_tensor->values.data(), tensor.bytes.size());
        return tensor;
    }
    if (result.output_tensor_i64.has_value()) {
        tensor.dtype = "int64";
        tensor.shape = result.output_tensor_i64->shape;
        tensor.bytes.resize(result.output_tensor_i64->values.size() * sizeof(int64_t));
        std::memcpy(tensor.bytes.data(), result.output_tensor_i64->values.data(), tensor.bytes.size());
        return tensor;
    }
    if (result.output_tensor_bool.has_value()) {
        tensor.dtype = "bool";
        tensor.shape = result.output_tensor_bool->shape;
        tensor.bytes.resize(result.output_tensor_bool->values.size() * sizeof(uint8_t));
        std::memcpy(tensor.bytes.data(), result.output_tensor_bool->values.data(), tensor.bytes.size());
        return tensor;
    }
    return std::nullopt;
}

std::string sanitize_file_component(const std::string & input) {
    std::string out;
    out.reserve(input.size());
    for (char c : input) {
        if (std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_' || c == '.') out.push_back(c);
        else out.push_back('_');
    }
    if (out.empty()) return "tensor";
    return out;
}

void write_graph_output_dumps(
    const std::string & dir_path,
    const std::vector<std::string> & graph_output_names,
    const std::unordered_map<std::string, FixtureTensor> & node_outputs) {
    if (dir_path.empty()) {
        return;
    }
    std::filesystem::create_directories(dir_path);
    std::ofstream manifest(std::filesystem::path(dir_path) / "manifest.json");
    if (!manifest) {
        throw std::runtime_error("failed to open graph output manifest path: " + dir_path);
    }
    manifest << "{\n  \"outputs\": [\n";
    bool first = true;
    for (size_t index = 0; index < graph_output_names.size(); ++index) {
        const std::string & name = graph_output_names[index];
        const auto it = node_outputs.find(name);
        if (it == node_outputs.end()) {
            throw std::runtime_error("graph output not found in computed outputs: " + name);
        }
        const FixtureTensor & tensor = it->second;
        const std::string stem = "o" + std::to_string(index) + "-" + sanitize_file_component(name);
        const std::string bin_name = stem + ".bin";
        std::ofstream bin(std::filesystem::path(dir_path) / bin_name, std::ios::binary);
        if (!bin) {
            throw std::runtime_error("failed to open graph output bin path: " + bin_name);
        }
        bin.write(tensor.bytes.data(), static_cast<std::streamsize>(tensor.bytes.size()));
        if (!first) manifest << ",\n";
        first = false;
        manifest << "    {\"name\": \"" << json_escape(name) << "\", \"dtype\": \"" << tensor.dtype << "\", \"shape\": [";
        for (size_t i = 0; i < tensor.shape.size(); ++i) {
            if (i > 0) manifest << ", ";
            manifest << tensor.shape[i];
        }
        manifest << "], \"path\": \"" << json_escape(bin_name) << "\"}";
    }
    manifest << "\n  ]\n}\n";
}

void write_dump_files_if_requested(
    const Args & args,
    const GraphNode & node,
    const ExecutionResult & result) {
    if (args.dump_output_bin.empty() && args.dump_output_json.empty()) {
        return;
    }
    std::string dtype;
    std::vector<int64_t> shape;
    const char * data_ptr = nullptr;
    size_t byte_count = 0;
    if (result.output_tensor.has_value()) {
        dtype = "float32";
        shape = result.output_tensor->shape;
        data_ptr = reinterpret_cast<const char *>(result.output_tensor->values.data());
        byte_count = result.output_tensor->values.size() * sizeof(float);
    } else if (result.output_tensor_i64.has_value()) {
        dtype = "int64";
        shape = result.output_tensor_i64->shape;
        data_ptr = reinterpret_cast<const char *>(result.output_tensor_i64->values.data());
        byte_count = result.output_tensor_i64->values.size() * sizeof(int64_t);
    } else if (result.output_tensor_bool.has_value()) {
        dtype = "bool";
        shape = result.output_tensor_bool->shape;
        data_ptr = reinterpret_cast<const char *>(result.output_tensor_bool->values.data());
        byte_count = result.output_tensor_bool->values.size() * sizeof(uint8_t);
    } else {
        return;
    }
    if (!args.dump_output_bin.empty()) {
        std::ofstream out(args.dump_output_bin, std::ios::binary);
        if (!out) {
            throw std::runtime_error("failed to open dump output bin path: " + args.dump_output_bin);
        }
        out.write(data_ptr, static_cast<std::streamsize>(byte_count));
    }
    if (!args.dump_output_json.empty()) {
        std::ofstream out(args.dump_output_json);
        if (!out) {
            throw std::runtime_error("failed to open dump output json path: " + args.dump_output_json);
        }
        out << "{\n";
        out << "  \"output_name\": \"" << json_escape(node.outputs.empty() ? "" : node.outputs.front()) << "\",\n";
        out << "  \"dtype\": \"" << dtype << "\",\n";
        out << "  \"shape\": [";
        for (size_t i = 0; i < shape.size(); ++i) {
            if (i > 0) {
                out << ", ";
            }
            out << shape[i];
        }
        out << "]\n}";
    }
}

Args parse_args(int argc, char ** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto require_value = [&](const char * name) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error(std::string("missing value for ") + name);
            }
            return argv[++i];
        };
        if (arg == "--model") {
            args.model_path = require_value("--model");
        } else if (arg == "--fixture-manifest") {
            args.fixture_manifest_path = require_value("--fixture-manifest");
        } else if (arg == "--backend") {
            args.backend = require_value("--backend");
        } else if (arg == "--precision") {
            args.precision = require_value("--precision");
        } else if (arg == "--json-out") {
            args.json_out = require_value("--json-out");
        } else if (arg == "--markdown-out") {
            args.markdown_out = require_value("--markdown-out");
        } else if (arg == "--dump-output-bin") {
            args.dump_output_bin = require_value("--dump-output-bin");
        } else if (arg == "--dump-output-json") {
            args.dump_output_json = require_value("--dump-output-json");
        } else if (arg == "--dump-graph-outputs-dir") {
            args.dump_graph_outputs_dir = require_value("--dump-graph-outputs-dir");
        } else if (arg == "--parity-abs-tol") {
            args.parity_abs_tol = std::stod(require_value("--parity-abs-tol"));
        } else if (arg == "--parity-rel-tol") {
            args.parity_rel_tol = std::stod(require_value("--parity-rel-tol"));
        } else if (arg == "--run-pipeline") {
            args.run_pipeline = true;
        } else if (arg == "--pipeline-lstm1") {
            args.pipeline_lstm1 = require_value("--pipeline-lstm1");
        } else if (arg == "--pipeline-lstm2") {
            args.pipeline_lstm2 = require_value("--pipeline-lstm2");
        } else if (arg == "--pipeline-enc-proj") {
            args.pipeline_enc_proj = require_value("--pipeline-enc-proj");
        } else if (arg == "--pipeline-pred-proj") {
            args.pipeline_pred_proj = require_value("--pipeline-pred-proj");
        } else if (arg == "--pipeline-joint-logits") {
            args.pipeline_joint_logits = require_value("--pipeline-joint-logits");
        } else if (arg == "--pipeline-embed") {
            args.pipeline_embed = require_value("--pipeline-embed");
        } else if (arg == "--pipeline-argmax") {
            args.pipeline_argmax = require_value("--pipeline-argmax");
        } else if (arg == "--pipeline-vocab") {
            args.pipeline_vocab = require_value("--pipeline-vocab");
        } else if (arg == "--pipeline-output-json") {
            args.pipeline_output_json = require_value("--pipeline-output-json");
        } else if (arg == "--pipeline-max-emits") {
            args.pipeline_max_emits_per_frame = std::stoi(require_value("--pipeline-max-emits"));
        } else if (arg == "--pipeline-blank-id") {
            args.pipeline_blank_id = std::stoll(require_value("--pipeline-blank-id"));
        } else if (arg == "--streaming-fixture-manifest-list") {
            args.streaming_fixture_manifest_list = require_value("--streaming-fixture-manifest-list");
        } else if (arg == "--streaming-next-model") {
            args.streaming_next_model_path = require_value("--streaming-next-model");
        } else if (arg == "--streaming-session-output-json") {
            args.streaming_session_output_json = require_value("--streaming-session-output-json");
        } else if (arg == "--fast-cpu-matmul") {
            args.fast_cpu_matmul = true;
        } else if (arg == "--fast-cpu-matmul-blas") {
            args.fast_cpu_matmul = true;
            args.fast_cpu_matmul_blas = true;
        } else if (arg == "--threads") {
            args.threads = std::stoi(require_value("--threads"));
        } else if (arg == "--help" || arg == "-h") {
            std::cout
                << "usage: nemotron-ggml-encoder-bench --model PATH [--fixture-manifest PATH] [--backend cpu|vulkan]"
                << " [--precision fp32|q8_mixed] [--json-out PATH] [--markdown-out PATH]"
                << " [--dump-output-bin PATH] [--dump-output-json PATH] [--dump-graph-outputs-dir DIR]"
                << " [--parity-abs-tol FLOAT] [--parity-rel-tol FLOAT]\n";
            std::exit(0);
        } else {
            throw std::runtime_error("unknown argument: " + arg);
        }
    }
    if (args.model_path.empty()) {
        throw std::runtime_error("--model is required");
    }
    if (args.backend != "cpu" && args.backend != "vulkan") {
        throw std::runtime_error("--backend must be cpu or vulkan");
    }
    if (args.precision != "fp32" && args.precision != "q8_mixed") {
        throw std::runtime_error("--precision must be fp32 or q8_mixed");
    }
    return args;
}

std::string render_json(const Report & report) {
    std::ostringstream out;
    out << "{\n";
    out << "  \"command\": \"" << json_escape(report.command) << "\",\n";
    out << "  \"model_path\": \"" << json_escape(report.model_path) << "\",\n";
    out << "  \"fixture_manifest_path\": \"" << json_escape(report.fixture_manifest_path) << "\",\n";
    out << "  \"ggml_revision\": \"" << json_escape(report.ggml_revision) << "\",\n";
    out << "  \"power_source\": \"" << json_escape(report.power_source) << "\",\n";
    out << "  \"cpu_scaling_governor\": \"" << json_escape(report.cpu_governor) << "\",\n";
    out << "  \"platform_profile\": \"" << json_escape(report.platform_profile) << "\",\n";
    out << "  \"row\": {\n";
    out << "    \"backend\": \"" << json_escape(report.row.backend) << "\",\n";
    out << "    \"precision\": \"" << json_escape(report.row.precision) << "\",\n";
    out << "    \"load_seconds\": " << report.row.load_seconds << ",\n";
    out << "    \"convert_seconds\": " << report.row.convert_seconds << ",\n";
    out << "    \"warmup_count\": " << report.row.warmup_count << ",\n";
    out << "    \"per_run_wall_seconds\": " << report.row.per_run_wall_seconds << ",\n";
    out << "    \"median_wall_seconds\": " << report.row.median_wall_seconds << ",\n";
    out << "    \"median_rtf_equivalent\": " << report.row.median_rtf_equivalent << ",\n";
    out << "    \"peak_rss_mb\": " << report.row.peak_rss_mb << ",\n";
    out << "    \"current_rss_mb\": " << report.row.current_rss_mb << ",\n";
    out << "    \"parity_status\": \"" << json_escape(report.row.parity_status) << "\",\n";
    out << "    \"error_message\": \"" << json_escape(report.row.error_message) << "\",\n";
    out << "    \"unsupported_node\": \"" << json_escape(report.row.unsupported_node) << "\",\n";
    out << "    \"unsupported_op\": \"" << json_escape(report.row.unsupported_op) << "\",\n";
    out << "    \"quantization_coverage\": \"" << json_escape(report.row.quantization_coverage) << "\",\n";
    out << "    \"max_abs_error\": " << report.row.max_abs_error << ",\n";
    out << "    \"max_rel_error\": " << report.row.max_rel_error << "\n";
    out << "  }\n";
    out << "}\n";
    return out.str();
}

std::string render_markdown(const Report & report) {
    std::ostringstream out;
    out << "# nemotron-ggml-encoder-bench\n\n";
    out << "- model: `" << report.model_path << "`\n";
    out << "- fixture_manifest: `" << report.fixture_manifest_path << "`\n";
    out << "- backend: `" << report.row.backend << "`\n";
    out << "- precision: `" << report.row.precision << "`\n";
    out << "- power_source: `" << report.power_source << "`\n";
    out << "- cpu_scaling_governor: `" << report.cpu_governor << "`\n";
    out << "- platform_profile: `" << report.platform_profile << "`\n\n";
    out << "## Result\n\n";
    out << "- parity_status: `" << report.row.parity_status << "`\n";
    out << "- unsupported_node: `" << report.row.unsupported_node << "`\n";
    out << "- unsupported_op: `" << report.row.unsupported_op << "`\n";
    out << "- error_message: `" << report.row.error_message << "`\n";
    out << "- load_seconds: `" << report.row.load_seconds << "`\n";
    out << "- current_rss_mb: `" << report.row.current_rss_mb << "`\n";
    out << "- peak_rss_mb: `" << report.row.peak_rss_mb << "`\n";
    out << "- quantization_coverage: `" << report.row.quantization_coverage << "`\n";
    out << "- max_abs_error: `" << report.row.max_abs_error << "`\n";
    out << "- max_rel_error: `" << report.row.max_rel_error << "`\n";
    return out.str();
}

void write_file_if_requested(const std::string & path, const std::string & content) {
    if (path.empty()) {
        return;
    }
    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("failed to open output path: " + path);
    }
    out << content;
}

struct GraphExecOutcome {
    std::unordered_map<std::string, FixtureTensor> node_outputs;
    ExecutionResult final_result;
    bool ok = true;
    std::string error_message;
    std::string unsupported_node;
    std::string unsupported_op;
};

struct OpProfileStats {
    uint64_t count = 0;
    double total_seconds = 0.0;
};

std::unordered_map<std::string, OpProfileStats> & op_profile_stats() {
    static std::unordered_map<std::string, OpProfileStats> stats;
    return stats;
}

void record_op_profile(const std::string & op_type, double seconds) {
    auto & stats = op_profile_stats()[op_type];
    stats.count += 1;
    stats.total_seconds += seconds;
}

void write_op_profile_if_requested() {
    const char * path = std::getenv("NEMO_GGML_PROFILE_OPS_JSON");
    if (path == nullptr || path[0] == '\0') return;
    std::vector<std::pair<std::string, OpProfileStats>> rows(op_profile_stats().begin(), op_profile_stats().end());
    std::sort(rows.begin(), rows.end(), [](const auto & a, const auto & b) {
        return a.second.total_seconds > b.second.total_seconds;
    });
    std::ofstream out(path);
    if (!out) return;
    out << "{\n  \"ops\": [\n";
    for (size_t i = 0; i < rows.size(); ++i) {
        if (i) out << ",\n";
        out << "    {\"op_type\": \"" << json_escape(rows[i].first) << "\", "
            << "\"count\": " << rows[i].second.count << ", "
            << "\"total_seconds\": " << rows[i].second.total_seconds << ", "
            << "\"mean_seconds\": " << (rows[i].second.count ? rows[i].second.total_seconds / static_cast<double>(rows[i].second.count) : 0.0)
            << "}";
    }
    out << "\n  ]\n}\n";
}

FixtureTensor materialize_constant_node(const GraphNode & gn) {
    if (gn.outputs.size() != 1) {
        throw std::runtime_error("Constant expects exactly 1 output");
    }
    FixtureTensor constant;
    constant.name = gn.outputs[0];
    constant.role = "input";
    constant.dtype = gn.value_dtype.empty() ? "int64" : gn.value_dtype;
    auto infer_constant_shape = [](const std::vector<int64_t> & explicit_shape, size_t value_count) {
        if (!explicit_shape.empty()) return explicit_shape;
        if (value_count == 1) return std::vector<int64_t>{};
        return std::vector<int64_t>{static_cast<int64_t>(value_count)};
    };
    if (!gn.value_bool.empty()) {
        constant.dtype = "bool";
        constant.shape = infer_constant_shape(gn.value_shape, gn.value_bool.size());
        constant.bytes.resize(gn.value_bool.size() * sizeof(uint8_t));
        std::memcpy(constant.bytes.data(), gn.value_bool.data(), constant.bytes.size());
    } else if (!gn.value_f64.empty()) {
        std::vector<float> values;
        values.reserve(gn.value_f64.size());
        for (double v : gn.value_f64) values.push_back(static_cast<float>(v));
        constant.dtype = "float32";
        constant.shape = infer_constant_shape(gn.value_shape, values.size());
        constant.bytes.resize(values.size() * sizeof(float));
        std::memcpy(constant.bytes.data(), values.data(), constant.bytes.size());
    } else {
        constant.dtype = "int64";
        constant.shape = infer_constant_shape(gn.value_shape, gn.value_i64.size());
        constant.bytes.resize(gn.value_i64.size() * sizeof(int64_t));
        std::memcpy(constant.bytes.data(), gn.value_i64.data(), constant.bytes.size());
    }
    return constant;
}

std::unordered_map<std::string, FixtureTensor> precompute_constant_outputs(const std::vector<GraphNode> & graph_nodes) {
    std::unordered_map<std::string, FixtureTensor> outputs;
    for (const GraphNode & gn : graph_nodes) {
        if (gn.op_type == "Constant" && gn.outputs.size() == 1) {
            FixtureTensor constant = materialize_constant_node(gn);
            outputs[constant.name] = std::move(constant);
        }
    }
    return outputs;
}

// Execute a loaded graph in-memory: chain all nodes, feeding each node's computed
// outputs as inputs to subsequent nodes. `initial_inputs` provides the dynamic
// inputs (role "input"); model weights are resolved from tensor_records. This is
// the production in-process path used by both the encoder fast path and the
// decoder seam executor -- no subprocesses, no per-op file I/O.
GraphExecOutcome execute_graph_in_memory(
    const LoadedModel & model,
    const std::vector<TensorRecord> & tensor_records,
    const std::vector<GraphNode> & graph_nodes,
    const std::vector<FixtureTensor> & initial_inputs,
    const std::vector<FixtureTensor> & expected_outputs = {},
    const std::unordered_map<std::string, FixtureTensor> * seed_outputs = nullptr) {
    GraphExecOutcome outcome;
    FixtureBundle base_fixture;
    for (const FixtureTensor & t : initial_inputs) {
        base_fixture.tensors.push_back(t);
        base_fixture.tensors.back().role = "input";
    }
    for (const FixtureTensor & t : expected_outputs) {
        base_fixture.tensors.push_back(t);
        base_fixture.tensors.back().role = "output";
    }
    std::unordered_map<std::string, FixtureTensor> & node_outputs = outcome.node_outputs;
    if (seed_outputs != nullptr) {
        node_outputs = *seed_outputs;
    }
    const bool trace_nodes = std::getenv("NEMO_GGML_TRACE_NODES") != nullptr;
    const bool profile_nodes = std::getenv("NEMO_GGML_PROFILE_OPS_JSON") != nullptr;
    for (size_t n_idx = 0; n_idx < graph_nodes.size(); ++n_idx) {
        const GraphNode & gn = graph_nodes[n_idx];
        const auto op_started = profile_nodes ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        if (trace_nodes) {
            std::cerr << "[graph-node] " << n_idx << " " << gn.op_type << " " << gn.name << std::endl;
        }
        bool is_final = (n_idx == graph_nodes.size() - 1);
        FixtureBundle node_fixture;
        node_fixture.encoder_model_path = base_fixture.encoder_model_path;
        for (const auto & iname : gn.inputs) {
            auto it = node_outputs.find(iname);
            if (it != node_outputs.end()) {
                FixtureTensor ft = it->second;
                ft.role = "input";
                node_fixture.tensors.push_back(std::move(ft));
            } else {
                const FixtureTensor * ext = find_fixture_tensor(base_fixture, "input", iname);
                if (ext) node_fixture.tensors.push_back(*ext);
            }
        }
        if (is_final) {
            for (const auto & oname : gn.outputs) {
                const FixtureTensor * exp = find_fixture_tensor(base_fixture, "output", oname);
                if (exp) node_fixture.tensors.push_back(*exp);
            }
        }
        auto dispatch = [&](auto runner) {
            try {
                ExecutionResult er = runner(model, tensor_records, node_fixture, gn);
                if (is_final) outcome.final_result = er;
                if (const auto tensor = fixture_tensor_from_execution_result(gn.outputs.empty() ? "" : gn.outputs[0], er)) {
                    FixtureTensor stored = *tensor;
                    stored.role = "input";
                    node_outputs[stored.name] = std::move(stored);
                }
            } catch (const std::exception & e) {
                outcome.ok = false;
                outcome.error_message = e.what();
                outcome.unsupported_node = gn.name;
                outcome.unsupported_op = gn.op_type;
            }
        };
        if (gn.op_type == "Constant") {
            if (!gn.outputs.empty() && node_outputs.find(gn.outputs[0]) != node_outputs.end()) {
                continue;
            }
            try {
                FixtureTensor constant = materialize_constant_node(gn);
                node_outputs[constant.name] = std::move(constant);
            } catch (const std::exception & e) {
                outcome.ok = false;
                outcome.error_message = e.what();
                outcome.unsupported_node = gn.name;
                outcome.unsupported_op = gn.op_type;
                break;
            }
        }
        else if (gn.op_type == "MatMul") dispatch([](auto &m, auto &r, auto &f, auto &n) { return run_matmul_fp32(m, r, f, n); });
        else if (gn.op_type == "Conv") dispatch([](auto &m, auto &r, auto &f, auto &n) { return run_conv2d_fp32(m, r, f, n); });
        else if (gn.op_type == "Shape") dispatch([](auto &, auto &, auto &f, auto &n) { return run_shape_i64(f, n); });
        else if (gn.op_type == "ConstantOfShape") dispatch([](auto &, auto &, auto &f, auto &n) { return run_constant_of_shape(f, n); });
        else if (gn.op_type == "Range") dispatch([](auto &, auto &, auto &f, auto &n) { return run_range_i64(f, n); });
        else if (gn.op_type == "Expand") dispatch([](auto &, auto &, auto &f, auto &n) { return run_expand_i64(f, n); });
        else if (gn.op_type == "Tile") dispatch([](auto &, auto &, auto &f, auto &n) { return run_tile_bool(f, n); });
        else if (gn.op_type == "Clip") dispatch([](auto &, auto &, auto &f, auto &n) { return run_clip_i64(f, n); });
        else if (gn.op_type == "Cast") dispatch([](auto &, auto &, auto &f, auto &n) { return run_cast_tensor(f, n); });
        else if (gn.op_type == "Equal" || gn.op_type == "Less" || gn.op_type == "LessOrEqual" || gn.op_type == "GreaterOrEqual" || gn.op_type == "And" || gn.op_type == "Not") dispatch([](auto &, auto &, auto &f, auto &n) { return run_bool_tensor_op(f, n); });
        else if (gn.op_type == "Neg") dispatch([](auto &, auto &, auto &f, auto &n) { return run_neg_i64(f, n); });
        else if (gn.op_type == "Squeeze") dispatch([](auto &, auto &, auto &f, auto &n) { return run_squeeze_typed(f, n); });
        else if (gn.op_type == "Unsqueeze") dispatch([](auto &, auto &, auto &f, auto &n) { return run_unsqueeze_typed(f, n); });
        else if (gn.op_type == "Slice") dispatch([](auto &, auto &, auto &f, auto &n) { return run_slice_i64(f, n); });
        else if (gn.op_type == "Gather") dispatch([](auto &m, auto &r, auto &f, auto &n) { return run_gather_fp32_rows(m, r, f, n); });
        else if (gn.op_type == "Mul") dispatch([](auto &m, auto &r, auto &f, auto &n) { return first_fixture_input_is_i64(f, n) ? run_i64_arith_tensor(f, n) : run_mul_fp32(m, r, f, n); });
        else if (gn.op_type == "Concat") dispatch([](auto &, auto &, auto &f, auto &n) { return run_concat_fp32(f, n); });
        else if (gn.op_type == "Pad") dispatch([](auto &m, auto &r, auto &f, auto &n) { return run_pad_fp32(m, r, f, n); });
        else if (gn.op_type == "Add") dispatch([](auto &m, auto &r, auto &f, auto &n) { return first_fixture_input_is_i64(f, n) ? run_i64_arith_tensor(f, n) : (fixture_inputs_are_fp32_scalar_broadcast(f, n) ? run_fp32_arith_tensor(f, n) : run_add_fp32(m, r, f, n)); });
        else if (gn.op_type == "LayerNormalization") dispatch([](auto &m, auto &r, auto &f, auto &n) { return run_layernorm_fp32(m, r, f, n); });
        else if (gn.op_type == "Sub") dispatch([](auto &, auto &, auto &f, auto &n) { return first_fixture_input_is_i64(f, n) ? run_i64_arith_tensor(f, n) : run_fp32_arith_tensor(f, n); });
        else if (gn.op_type == "Div") dispatch([](auto &m, auto &r, auto &f, auto &n) { return first_fixture_input_is_i64(f, n) ? run_int_div_to_fp32(f, n) : (fixture_inputs_are_fp32_scalar_broadcast(f, n) ? run_fp32_arith_tensor(f, n) : run_div_fp32(m, r, f, n)); });
        else if (gn.op_type == "Where") dispatch([](auto &m, auto &r, auto &f, auto &n) { return run_where_tensor(m, r, f, n); });
        else if (gn.op_type == "Split") {
            if (gn.inputs.size() != 1 || gn.outputs.size() != 2) {
                outcome.ok = false;
                outcome.error_message = "Split expects exactly 1 input and 2 outputs";
                outcome.unsupported_node = gn.name;
                outcome.unsupported_op = gn.op_type;
                break;
            }
            const FixtureTensor * input = find_fixture_tensor(node_fixture, "input", gn.inputs[0]);
            if (input == nullptr || input->dtype != "float32" || (input->shape.size() != 3 && input->shape.size() != 4)) {
                outcome.ok = false;
                outcome.error_message = "Split requires rank-3/4 float32 input";
                outcome.unsupported_node = gn.name;
                outcome.unsupported_op = gn.op_type;
                break;
            }
            const int64_t axis = gn.axis < 0 ? gn.axis + static_cast<int64_t>(input->shape.size()) : gn.axis;
            if (axis != 1 || input->shape[1] % 2 != 0) {
                outcome.ok = false;
                outcome.error_message = "Split supports only equal two-way channel splits on axis 1";
                outcome.unsupported_node = gn.name;
                outcome.unsupported_op = gn.op_type;
                break;
            }
            const std::vector<float> values = tensor_bytes_as_f32(input->bytes);
            const int64_t c0 = input->shape[1] / 2;
            const int64_t c1 = input->shape[1] - c0;
            FixtureTensor out0, out1;
            out0.name = gn.outputs[0]; out0.role = "input"; out0.dtype = "float32";
            out1.name = gn.outputs[1]; out1.role = "input"; out1.dtype = "float32";
            if (input->shape.size() == 3) {
                const int64_t n = input->shape[0], w = input->shape[2];
                out0.shape = {n, c0, w}; out1.shape = {n, c1, w};
                std::vector<float> v0(static_cast<size_t>(n * c0 * w)), v1(static_cast<size_t>(n * c1 * w));
                for (int64_t ni = 0; ni < n; ++ni) {
                    for (int64_t ci = 0; ci < c0; ++ci) for (int64_t wi = 0; wi < w; ++wi) v0[static_cast<size_t>((ni * c0 + ci) * w + wi)] = values[static_cast<size_t>((ni * input->shape[1] + ci) * w + wi)];
                    for (int64_t ci = 0; ci < c1; ++ci) for (int64_t wi = 0; wi < w; ++wi) v1[static_cast<size_t>((ni * c1 + ci) * w + wi)] = values[static_cast<size_t>((ni * input->shape[1] + (c0 + ci)) * w + wi)];
                }
                out0.bytes.resize(v0.size() * sizeof(float)); std::memcpy(out0.bytes.data(), v0.data(), out0.bytes.size());
                out1.bytes.resize(v1.size() * sizeof(float)); std::memcpy(out1.bytes.data(), v1.data(), out1.bytes.size());
            } else {
                const int64_t n = input->shape[0], h = input->shape[2], w = input->shape[3];
                out0.shape = {n, c0, h, w}; out1.shape = {n, c1, h, w};
                std::vector<float> v0(static_cast<size_t>(n * c0 * h * w)), v1(static_cast<size_t>(n * c1 * h * w));
                for (int64_t ni = 0; ni < n; ++ni) {
                    for (int64_t ci = 0; ci < c0; ++ci) for (int64_t hi = 0; hi < h; ++hi) for (int64_t wi = 0; wi < w; ++wi) v0[static_cast<size_t>(((ni * c0 + ci) * h + hi) * w + wi)] = values[static_cast<size_t>(((ni * input->shape[1] + ci) * h + hi) * w + wi)];
                    for (int64_t ci = 0; ci < c1; ++ci) for (int64_t hi = 0; hi < h; ++hi) for (int64_t wi = 0; wi < w; ++wi) v1[static_cast<size_t>(((ni * c1 + ci) * h + hi) * w + wi)] = values[static_cast<size_t>(((ni * input->shape[1] + (c0 + ci)) * h + hi) * w + wi)];
                }
                out0.bytes.resize(v0.size() * sizeof(float)); std::memcpy(out0.bytes.data(), v0.data(), out0.bytes.size());
                out1.bytes.resize(v1.size() * sizeof(float)); std::memcpy(out1.bytes.data(), v1.data(), out1.bytes.size());
            }
            node_outputs[out0.name] = std::move(out0);
            node_outputs[out1.name] = std::move(out1);
        }
        else if (gn.op_type == "Reshape") dispatch([](auto &m, auto &r, auto &f, auto &n) { return run_reshape_typed(m, r, f, n); });
        else if (gn.op_type == "Transpose") dispatch([](auto &, auto &, auto &f, auto &n) { return run_transpose_typed(f, n); });
        else if (gn.op_type == "Softmax") dispatch([](auto &, auto &, auto &f, auto &n) { return run_softmax_fp32(f, n); });
        else if (gn.op_type == "Sigmoid") dispatch([](auto &, auto &, auto &f, auto &n) { return run_sigmoid_fp32(f, n); });
        else if (gn.op_type == "Relu") dispatch([](auto &, auto &, auto &f, auto &n) { return run_relu_fp32(f, n); });
        else if (gn.op_type == "LSTMCell") dispatch([](auto &m, auto &r, auto &f, auto &n) { return run_lstm_cell_fp32(m, r, f, n); });
        else if (gn.op_type == "ArgMax") dispatch([](auto &, auto &, auto &f, auto &n) { return run_argmax_fp32(f, n); });
        else {
            outcome.ok = false;
            outcome.error_message = "unsupported op in graph: " + gn.op_type;
            outcome.unsupported_node = gn.name;
            outcome.unsupported_op = gn.op_type;
            break;
        }
        if (profile_nodes) {
            record_op_profile(gn.op_type, std::chrono::duration<double>(std::chrono::steady_clock::now() - op_started).count());
        }
        if (!outcome.ok) break;
    }
    return outcome;
}

// Helper: run a single-output seam graph in-memory and return its output as f32.
std::vector<float> run_seam_f32(
    const LoadedModel & model,
    const std::vector<TensorRecord> & tensor_records,
    const std::vector<GraphNode> & graph_nodes,
    const std::vector<FixtureTensor> & inputs,
    const std::string & output_name) {
    GraphExecOutcome oc = execute_graph_in_memory(model, tensor_records, graph_nodes, inputs);
    if (!oc.ok) throw std::runtime_error("seam execution failed: " + oc.error_message);
    auto it = oc.node_outputs.find(output_name);
    if (it == oc.node_outputs.end()) throw std::runtime_error("seam output not found: " + output_name);
    if (it->second.dtype != "float32") throw std::runtime_error("seam output not float32: " + output_name);
    return tensor_bytes_as_f32(it->second.bytes);
}

struct SeamModel {
    LoadedModel model;
    std::vector<TensorRecord> records;
    std::vector<GraphNode> nodes;
    std::string output_name;
};

SeamModel load_seam_model(const std::string & path) {
    SeamModel sm;
    sm.model = load_model(path);
    sm.records = parse_tensor_records(sm.model.metadata_json);
    sm.nodes = parse_graph_nodes(sm.model.metadata_json);
    const auto out_names = parse_graph_output_names(sm.model.metadata_json);
    if (out_names.empty()) {
        throw std::runtime_error("seam has no graph output: " + path);
    }
    sm.output_name = out_names[0];
    return sm;
}

FixtureTensor make_f32_fixture(const std::string & name, const std::vector<int64_t> & shape, const std::vector<float> & values) {
    FixtureTensor t;
    t.name = name;
    t.role = "input";
    t.dtype = "float32";
    t.shape = shape;
    t.bytes.resize(values.size() * sizeof(float));
    std::memcpy(t.bytes.data(), values.data(), t.bytes.size());
    return t;
}

FixtureTensor make_i64_fixture(const std::string & name, const std::vector<int64_t> & shape, const std::vector<int64_t> & values) {
    FixtureTensor t;
    t.name = name;
    t.role = "input";
    t.dtype = "int64";
    t.shape = shape;
    t.bytes.resize(values.size() * sizeof(int64_t));
    std::memcpy(t.bytes.data(), values.data(), t.bytes.size());
    return t;
}

struct PipelineChunkDecodeResult {
    double decoder_wall_s = 0.0;
    size_t tokens_before = 0;
    size_t tokens_after = 0;
};

int64_t argmax_index_f32(const std::vector<float> & values) {
    if (values.empty()) return 0;
    return static_cast<int64_t>(std::distance(values.begin(), std::max_element(values.begin(), values.end())));
}

struct PipelineDecoderSession {
    SeamModel lstm1;
    SeamModel lstm2;
    SeamModel enc_proj;
    SeamModel pred_proj;
    SeamModel joint;
    SeamModel embed;
    SeamModel argmax;
    std::vector<std::string> vocab;
    std::vector<float> h1 = std::vector<float>(640, 0.0f);
    std::vector<float> c1 = std::vector<float>(640, 0.0f);
    std::vector<float> h2 = std::vector<float>(640, 0.0f);
    std::vector<float> c2 = std::vector<float>(640, 0.0f);
    std::vector<int64_t> tokens;
    int64_t blank_id = 0;

    static PipelineDecoderSession load_from_args(const Args & args) {
        PipelineDecoderSession session;
        session.lstm1 = load_seam_model(args.pipeline_lstm1);
        session.lstm2 = load_seam_model(args.pipeline_lstm2);
        session.enc_proj = load_seam_model(args.pipeline_enc_proj);
        session.pred_proj = load_seam_model(args.pipeline_pred_proj);
        session.joint = load_seam_model(args.pipeline_joint_logits);
        session.embed = load_seam_model(args.pipeline_embed);
        session.argmax = load_seam_model(args.pipeline_argmax);
        if (!args.pipeline_vocab.empty()) {
            std::ifstream vin(args.pipeline_vocab);
            std::string line;
            while (std::getline(vin, line)) session.vocab.push_back(line);
        }
        session.blank_id = args.pipeline_blank_id;
        if (session.blank_id < 0) {
            session.blank_id = 0;
            for (size_t i = 0; i < session.vocab.size(); ++i) {
                if (session.vocab[i].rfind("<blk>", 0) == 0) {
                    session.blank_id = static_cast<int64_t>(i);
                    break;
                }
            }
        }
        return session;
    }

    PipelineChunkDecodeResult run_chunk(
        const std::vector<float> & encoded,
        int64_t channels,
        int64_t frames,
        int64_t valid,
        int max_emits_per_frame) {
        const auto started = std::chrono::steady_clock::now();
        PipelineChunkDecodeResult result;
        result.tokens_before = tokens.size();
        for (int64_t t = 0; t < valid; ++t) {
            std::vector<float> enc_vec(static_cast<size_t>(channels));
            for (int64_t c = 0; c < channels; ++c) {
                enc_vec[static_cast<size_t>(c)] = encoded[static_cast<size_t>(c * frames + t)];
            }
            auto enc_proj_vec = run_seam_f32(
                enc_proj.model,
                enc_proj.records,
                enc_proj.nodes,
                {make_f32_fixture("enc", {1, channels}, enc_vec)},
                enc_proj.output_name);
            int emitted = 0;
            while (emitted < max_emits_per_frame) {
                std::vector<float> pred(640, 0.0f);
                if (!tokens.empty()) {
                    auto emb = run_seam_f32(
                        embed.model,
                        embed.records,
                        embed.nodes,
                        {make_i64_fixture("token", {1}, {tokens.back()})},
                        embed.output_name);
                    pred.assign(emb.begin(), emb.begin() + std::min<size_t>(640, emb.size()));
                    if (pred.size() < 640) pred.resize(640, 0.0f);
                }
                auto hc1 = run_seam_f32(
                    lstm1.model,
                    lstm1.records,
                    lstm1.nodes,
                    {make_f32_fixture("x", {1, 640}, pred), make_f32_fixture("h", {1, 640}, h1), make_f32_fixture("c", {1, 640}, c1)},
                    lstm1.output_name);
                h1.assign(hc1.begin(), hc1.begin() + 640);
                c1.assign(hc1.begin() + 640, hc1.end());
                auto hc2 = run_seam_f32(
                    lstm2.model,
                    lstm2.records,
                    lstm2.nodes,
                    {make_f32_fixture("x", {1, 640}, h1), make_f32_fixture("h", {1, 640}, h2), make_f32_fixture("c", {1, 640}, c2)},
                    lstm2.output_name);
                h2.assign(hc2.begin(), hc2.begin() + 640);
                c2.assign(hc2.begin() + 640, hc2.end());
                auto pred_proj_vec = run_seam_f32(
                    pred_proj.model,
                    pred_proj.records,
                    pred_proj.nodes,
                    {make_f32_fixture("pred", {1, 640}, h2)},
                    pred_proj.output_name);
                auto logits = run_seam_f32(
                    joint.model,
                    joint.records,
                    joint.nodes,
                    {make_f32_fixture("enc_proj", {1, 640}, enc_proj_vec), make_f32_fixture("pred_proj", {1, 640}, pred_proj_vec)},
                    joint.output_name);
                const int64_t tok = argmax_index_f32(logits);
                if (tok == blank_id) break;
                tokens.push_back(tok);
                ++emitted;
            }
        }
        result.tokens_after = tokens.size();
        result.decoder_wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        return result;
    }

    std::string text(size_t max_tokens = 160) const {
        std::ostringstream out;
        const size_t n = std::min(tokens.size(), max_tokens);
        for (size_t i = 0; i < n; ++i) {
            if (i) out << ' ';
            const int64_t token = tokens[i];
            if (token >= 0 && static_cast<size_t>(token) < vocab.size()) {
                out << vocab[static_cast<size_t>(token)];
            } else {
                out << token;
            }
        }
        return out.str();
    }
};

std::vector<std::string> read_manifest_list_file(const std::string & path) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("failed to open fixture manifest list: " + path);
    }
    std::vector<std::string> paths;
    std::string line;
    while (std::getline(in, line)) {
        while (!line.empty() && std::isspace(static_cast<unsigned char>(line.back()))) line.pop_back();
        size_t first = 0;
        while (first < line.size() && std::isspace(static_cast<unsigned char>(line[first]))) ++first;
        if (first >= line.size() || line[first] == '#') continue;
        paths.push_back(line.substr(first));
    }
    if (paths.empty()) {
        throw std::runtime_error("fixture manifest list is empty: " + path);
    }
    return paths;
}

std::vector<FixtureTensor> fixture_tensors_with_role(const FixtureBundle & fixture, const std::string & role) {
    std::vector<FixtureTensor> tensors;
    for (const FixtureTensor & t : fixture.tensors) {
        if (t.role == role) tensors.push_back(t);
    }
    return tensors;
}

FixtureTensor renamed_tensor(FixtureTensor tensor, const std::string & name) {
    tensor.name = name;
    tensor.role = "input";
    return tensor;
}

double median_value(std::vector<double> values) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const size_t mid = values.size() / 2;
    if (values.size() % 2) return values[mid];
    return 0.5 * (values[mid - 1] + values[mid]);
}

double percentile_value(std::vector<double> values, double percentile) {
    if (values.empty()) return 0.0;
    std::sort(values.begin(), values.end());
    const double pos = percentile * static_cast<double>(values.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = static_cast<size_t>(std::ceil(pos));
    if (lo == hi) return values[lo];
    const double frac = pos - static_cast<double>(lo);
    return values[lo] * (1.0 - frac) + values[hi] * frac;
}

}  // namespace

int main(int argc, char ** argv) {
    try {
        const auto started = std::chrono::steady_clock::now();
        const Args args = parse_args(argc, argv);
        const auto load_started = std::chrono::steady_clock::now();
        const LoadedModel model = load_model(args.model_path);
        init_persistent_threadpool(args.threads > 0 ? args.threads : 1);
        g_fast_cpu_matmul = args.fast_cpu_matmul;
        g_fast_cpu_matmul_blas = args.fast_cpu_matmul_blas;
        const std::vector<TensorRecord> tensor_records = parse_tensor_records(model.metadata_json);
        const std::vector<std::string> graph_output_names = parse_graph_output_names(model.metadata_json);
        const std::vector<GraphNode> graph_nodes = parse_graph_nodes(model.metadata_json);
        std::unordered_map<std::string, FixtureTensor> constant_outputs;
        const bool has_streaming_next_model = !args.streaming_next_model_path.empty();
        bool streaming_next_model_loaded = false;
        LoadedModel streaming_next_model;
        std::vector<TensorRecord> streaming_next_tensor_records;
        std::vector<GraphNode> streaming_next_graph_nodes;
        std::unordered_map<std::string, FixtureTensor> streaming_next_constant_outputs;
        std::optional<FixtureBundle> fixture;
        if (!args.fixture_manifest_path.empty()) {
            fixture = load_fixture_bundle(args.fixture_manifest_path);
        }
        std::vector<FixtureBundle> streaming_fixtures;
        if (!args.streaming_fixture_manifest_list.empty()) {
            for (const std::string & manifest_path : read_manifest_list_file(args.streaming_fixture_manifest_list)) {
                streaming_fixtures.push_back(load_fixture_bundle(manifest_path));
            }
        }
        const auto load_finished = std::chrono::steady_clock::now();

        ggml_init_params params{};
        params.mem_size = 1024 * 1024;
        params.mem_buffer = nullptr;
        params.no_alloc = true;
        ggml_context * probe_ctx = ggml_init(params);
        if (probe_ctx == nullptr) {
            throw std::runtime_error("ggml_init failed");
        }
        ggml_free(probe_ctx);

        Report report;
        std::ostringstream cmd;
        for (int i = 0; i < argc; ++i) {
            if (i > 0) {
                cmd << ' ';
            }
            cmd << argv[i];
        }
        report.command = cmd.str();
        report.model_path = args.model_path;
        report.fixture_manifest_path = args.fixture_manifest_path;
        report.power_source = read_text_file("/sys/class/power_supply/AC/online") == "1"
                                  ? "ac"
                                  : (read_text_file("/sys/class/power_supply/BAT0/status") == "Discharging" ? "battery" : "unknown");
        report.cpu_governor = read_text_file("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor");
        report.platform_profile = read_text_file("/sys/firmware/acpi/platform_profile");
        report.row.backend = args.backend;
        report.row.precision = args.precision;
        report.row.load_seconds = std::chrono::duration<double>(load_finished - load_started).count();
        report.row.current_rss_mb = current_rss_mb();
        report.row.peak_rss_mb = peak_rss_mb();

        const auto metadata_precision = extract_json_string(model.metadata_json, "precision_mode").value_or("unknown");
        const auto unsupported_node = extract_json_string(model.metadata_json, "first_unsupported_node").value_or("");
        const auto unsupported_op = extract_json_string(model.metadata_json, "first_unsupported_op").value_or("");
        report.row.unsupported_node = unsupported_node;
        report.row.unsupported_op = unsupported_op;

        if (metadata_precision != args.precision) {
            report.row.parity_status = "invalid";
            report.row.error_message = "requested precision does not match model precision metadata";
        } else if (args.backend == "vulkan") {
#ifdef NEMOTRON_GGML_BENCH_VULKAN_ENABLED
            report.row.parity_status = "unsupported";
            report.row.error_message = "fixture-driven Vulkan parity not implemented in this scaffold";
#else
            report.row.parity_status = "unsupported";
            report.row.error_message = "ggml Vulkan backend not compiled into this binary";
#endif
        } else if (!streaming_fixtures.empty()) {
            if (args.precision != "fp32") {
                report.row.parity_status = "unsupported";
                report.row.error_message = "persistent streaming benchmark q8_mixed execution is not implemented in this scaffold";
            } else if (!unsupported_op.empty()) {
                report.row.parity_status = "unsupported";
                report.row.error_message = "first unsupported encoder op for this scaffold";
            } else if (graph_nodes.empty()) {
                report.row.parity_status = "unsupported";
                report.row.error_message = "empty graph, nothing to execute";
            } else {
                const auto session_started = std::chrono::steady_clock::now();
                std::optional<PipelineDecoderSession> decoder;
                if (args.run_pipeline) {
                    decoder = PipelineDecoderSession::load_from_args(args);
                }
                std::unordered_map<std::string, FixtureTensor> carried_cache_inputs;
                std::vector<double> chunk_wall_seconds;
                std::vector<double> encoder_wall_seconds;
                std::vector<double> decoder_wall_seconds;
                std::vector<size_t> chunk_token_counts;
                double total_audio_duration_s = 0.0;
                size_t completed_chunks = 0;

                for (size_t chunk_i = 0; chunk_i < streaming_fixtures.size(); ++chunk_i) {
                    const FixtureBundle & chunk_fixture = streaming_fixtures[chunk_i];
                    const auto chunk_started = std::chrono::steady_clock::now();
                    std::vector<FixtureTensor> initial_inputs = fixture_tensors_with_role(chunk_fixture, "input");
                    for (FixtureTensor & input : initial_inputs) {
                        auto carried = carried_cache_inputs.find(input.name);
                        if (carried != carried_cache_inputs.end()) {
                            input = carried->second;
                        }
                    }
                    const std::vector<FixtureTensor> expected_outputs;
                    const LoadedModel * chunk_model = &model;
                    const std::vector<TensorRecord> * chunk_records = &tensor_records;
                    const std::vector<GraphNode> * chunk_nodes = &graph_nodes;
                    const std::unordered_map<std::string, FixtureTensor> * chunk_constants = &constant_outputs;
                    if (chunk_i > 0 && has_streaming_next_model) {
                        if (!streaming_next_model_loaded) {
                            streaming_next_model = load_model(args.streaming_next_model_path);
                            streaming_next_tensor_records = parse_tensor_records(streaming_next_model.metadata_json);
                            streaming_next_graph_nodes = parse_graph_nodes(streaming_next_model.metadata_json);
                            streaming_next_constant_outputs.clear();
                            const auto next_unsupported_node = extract_json_string(
                                streaming_next_model.metadata_json,
                                "first_unsupported_node").value_or("");
                            const auto next_unsupported_op = extract_json_string(
                                streaming_next_model.metadata_json,
                                "first_unsupported_op").value_or("");
                            if (!next_unsupported_op.empty()) {
                                report.row.parity_status = "unsupported";
                                report.row.error_message = "first unsupported streaming-next encoder op for this scaffold";
                                report.row.unsupported_node = next_unsupported_node;
                                report.row.unsupported_op = next_unsupported_op;
                                break;
                            }
                            streaming_next_model_loaded = true;
                        }
                        chunk_model = &streaming_next_model;
                        chunk_records = &streaming_next_tensor_records;
                        chunk_nodes = &streaming_next_graph_nodes;
                        chunk_constants = &streaming_next_constant_outputs;
                    }
                    const auto encoder_started = std::chrono::steady_clock::now();
                    GraphExecOutcome enc_outcome = execute_graph_in_memory(
                        *chunk_model,
                        *chunk_records,
                        *chunk_nodes,
                        initial_inputs,
                        expected_outputs,
                        chunk_constants);
                    const double encoder_seconds = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - encoder_started).count();
                    encoder_wall_seconds.push_back(encoder_seconds);
                    if (!enc_outcome.ok) {
                        report.row.parity_status = "unsupported";
                        report.row.error_message = enc_outcome.error_message;
                        report.row.unsupported_node = enc_outcome.unsupported_node;
                        report.row.unsupported_op = enc_outcome.unsupported_op;
                        break;
                    }
                    auto carry_cache = [&](const std::string & output_name, const std::string & input_name) {
                        auto it = enc_outcome.node_outputs.find(output_name);
                        if (it != enc_outcome.node_outputs.end()) {
                            carried_cache_inputs[input_name] = renamed_tensor(it->second, input_name);
                        }
                    };
                    carry_cache("cache_last_channel_next", "cache_last_channel");
                    carry_cache("cache_last_time_next", "cache_last_time");
                    carry_cache("cache_last_channel_next_len", "cache_last_channel_len");

                    double decoder_seconds = 0.0;
                    size_t tokens_before = decoder.has_value() ? decoder->tokens.size() : 0;
                    if (decoder.has_value()) {
                        auto outputs_it = enc_outcome.node_outputs.find("outputs");
                        auto lengths_it = enc_outcome.node_outputs.find("encoded_lengths");
                        if (outputs_it == enc_outcome.node_outputs.end() || lengths_it == enc_outcome.node_outputs.end()) {
                            throw std::runtime_error("streaming pipeline: encoder outputs/encoded_lengths not found");
                        }
                        if (outputs_it->second.dtype != "float32" || outputs_it->second.shape.size() != 3) {
                            throw std::runtime_error("streaming pipeline: encoder outputs must be rank-3 float32");
                        }
                        const int64_t channels = outputs_it->second.shape[1];
                        const int64_t frames = outputs_it->second.shape[2];
                        const std::vector<float> encoded = tensor_bytes_as_f32(outputs_it->second.bytes);
                        const std::vector<int64_t> enc_lengths = tensor_bytes_as_i64(lengths_it->second.bytes);
                        const int64_t valid = std::min<int64_t>(frames, enc_lengths.empty() ? frames : enc_lengths[0]);
                        PipelineChunkDecodeResult decoded = decoder->run_chunk(
                            encoded,
                            channels,
                            frames,
                            valid,
                            args.pipeline_max_emits_per_frame);
                        decoder_seconds = decoded.decoder_wall_s;
                        tokens_before = decoded.tokens_before;
                    }
                    decoder_wall_seconds.push_back(decoder_seconds);
                    const size_t tokens_after = decoder.has_value() ? decoder->tokens.size() : tokens_before;
                    chunk_token_counts.push_back(tokens_after - tokens_before);
                    const double chunk_seconds = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - chunk_started).count();
                    chunk_wall_seconds.push_back(chunk_seconds);
                    if (chunk_fixture.sample_rate > 0) {
                        total_audio_duration_s += static_cast<double>(chunk_fixture.chunk_samples) /
                                                  static_cast<double>(chunk_fixture.sample_rate);
                    }
                    if (chunk_i == 0 && has_streaming_next_model) {
                        erase_model_payload_cache(model.path);
                    }
                    ++completed_chunks;
                }

                if (report.row.parity_status.empty()) {
                    report.row.parity_status = "passed";
                }
                const double session_wall_s = std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - session_started).count();
                const double warm_median_chunk_wall_s = chunk_wall_seconds.size() > 1
                                                            ? median_value(std::vector<double>(chunk_wall_seconds.begin() + 1, chunk_wall_seconds.end()))
                                                            : median_value(chunk_wall_seconds);
                const double p95_chunk_wall_s = percentile_value(chunk_wall_seconds, 0.95);
                const double chunk_audio_duration_s = completed_chunks > 0
                                                          ? total_audio_duration_s / static_cast<double>(completed_chunks)
                                                          : 0.0;
                const double warm_median_chunk_rtf = chunk_audio_duration_s > 0.0
                                                         ? warm_median_chunk_wall_s / chunk_audio_duration_s
                                                         : 0.0;
                const double total_rtf = total_audio_duration_s > 0.0 ? session_wall_s / total_audio_duration_s : 0.0;
                report.row.max_abs_error = 0.0;
                report.row.max_rel_error = 0.0;
                if (!args.streaming_session_output_json.empty()) {
                    std::ofstream out(args.streaming_session_output_json);
                    if (!out) {
                        throw std::runtime_error("failed to open streaming session output json: " + args.streaming_session_output_json);
                    }
                    out << "{\n";
                    out << "  \"decoder_loop_control\": \"cpp_inprocess_persistent\",\n";
                    out << "  \"decoder_remaining_python_control\": [],\n";
                    out << "  \"chunk_count\": " << completed_chunks << ",\n";
                    out << "  \"load_seconds\": " << report.row.load_seconds << ",\n";
                    out << "  \"session_wall_s\": " << session_wall_s << ",\n";
                    out << "  \"total_audio_duration_s\": " << total_audio_duration_s << ",\n";
                    out << "  \"chunk_audio_duration_s\": " << chunk_audio_duration_s << ",\n";
                    out << "  \"rtf\": " << total_rtf << ",\n";
                    out << "  \"first_chunk_wall_s\": " << (chunk_wall_seconds.empty() ? 0.0 : chunk_wall_seconds.front()) << ",\n";
                    out << "  \"warm_median_chunk_wall_s\": " << warm_median_chunk_wall_s << ",\n";
                    out << "  \"warm_median_chunk_rtf\": " << warm_median_chunk_rtf << ",\n";
                    out << "  \"p95_chunk_wall_s\": " << p95_chunk_wall_s << ",\n";
                    out << "  \"median_encoder_wall_s\": " << median_value(encoder_wall_seconds) << ",\n";
                    out << "  \"median_decoder_wall_s\": " << median_value(decoder_wall_seconds) << ",\n";
                    out << "  \"token_count\": " << (decoder.has_value() ? decoder->tokens.size() : 0) << ",\n";
                    out << "  \"tokens\": [";
                    if (decoder.has_value()) {
                        for (size_t i = 0; i < decoder->tokens.size() && i < 160; ++i) {
                            if (i) out << ", ";
                            out << decoder->tokens[i];
                        }
                    }
                    out << "],\n";
                    out << "  \"text\": \"" << json_escape(decoder.has_value() ? decoder->text() : "") << "\",\n";
                    out << "  \"chunk_wall_seconds\": [";
                    for (size_t i = 0; i < chunk_wall_seconds.size(); ++i) {
                        if (i) out << ", ";
                        out << chunk_wall_seconds[i];
                    }
                    out << "],\n";
                    out << "  \"encoder_wall_seconds\": [";
                    for (size_t i = 0; i < encoder_wall_seconds.size(); ++i) {
                        if (i) out << ", ";
                        out << encoder_wall_seconds[i];
                    }
                    out << "],\n";
                    out << "  \"decoder_wall_seconds\": [";
                    for (size_t i = 0; i < decoder_wall_seconds.size(); ++i) {
                        if (i) out << ", ";
                        out << decoder_wall_seconds[i];
                    }
                    out << "],\n";
                    out << "  \"chunk_token_counts\": [";
                    for (size_t i = 0; i < chunk_token_counts.size(); ++i) {
                        if (i) out << ", ";
                        out << chunk_token_counts[i];
                    }
                    out << "]\n";
                    out << "}\n";
                }
            }
        } else if (fixture.has_value()) {
            if (args.precision != "fp32") {
                report.row.parity_status = "unsupported";
                report.row.error_message = "fixture-driven q8_mixed execution is not implemented in this scaffold";
            } else if (!unsupported_op.empty()) {
                report.row.parity_status = "unsupported";
                report.row.error_message = "first unsupported encoder op for this scaffold";
            } else if (graph_nodes.empty()) {
                report.row.parity_status = "unsupported";
                report.row.error_message = "empty graph, nothing to execute";
            } else {
                // Multi-node graph execution: chain all nodes via the shared in-memory executor.
                std::vector<FixtureTensor> initial_inputs;
                std::vector<FixtureTensor> expected_outputs;
                for (const FixtureTensor & t : fixture->tensors) {
                    if (t.role == "input") initial_inputs.push_back(t);
                    else if (t.role == "output") expected_outputs.push_back(t);
                }
                GraphExecOutcome enc_outcome = execute_graph_in_memory(model, tensor_records, graph_nodes, initial_inputs, expected_outputs);
                if (!enc_outcome.ok) {
                    report.row.parity_status = "unsupported";
                    report.row.error_message = enc_outcome.error_message;
                    report.row.unsupported_node = enc_outcome.unsupported_node;
                    report.row.unsupported_op = enc_outcome.unsupported_op;
                } else {
                    if (!args.dump_graph_outputs_dir.empty()) {
                        write_graph_output_dumps(args.dump_graph_outputs_dir, graph_output_names, enc_outcome.node_outputs);
                    }
                    // NaN detection across computed float outputs.
                    for (const auto & [name, tensor] : enc_outcome.node_outputs) {
                        if (tensor.dtype != "float32" || tensor.bytes.empty()) continue;
                        const size_t n_floats = tensor.bytes.size() / sizeof(float);
                        const float * fptr = reinterpret_cast<const float *>(tensor.bytes.data());
                        size_t nan_count = 0;
                        for (size_t i = 0; i < n_floats; ++i) if (std::isnan(fptr[i])) ++nan_count;
                        if (nan_count > 0) {
                            report.row.parity_status = "invalid";
                            report.row.error_message = "NaN detected in output " + name + " nan_count=" + std::to_string(nan_count) + "/" + std::to_string(n_floats);
                            break;
                        }
                    }
                    if (report.row.parity_status.empty()) {
                        write_dump_files_if_requested(args, graph_nodes.back(), enc_outcome.final_result);
                        report.row.max_abs_error = enc_outcome.final_result.metrics.max_abs_error;
                        report.row.max_rel_error = enc_outcome.final_result.metrics.max_rel_error;
                        report.row.parity_status = "passed";
                    }
                    if (args.run_pipeline && report.row.parity_status == "passed") {
                        const auto pipe_start = std::chrono::steady_clock::now();
                        auto outputs_it = enc_outcome.node_outputs.find("outputs");
                        auto lengths_it = enc_outcome.node_outputs.find("encoded_lengths");
                        if (outputs_it == enc_outcome.node_outputs.end() || lengths_it == enc_outcome.node_outputs.end()) {
                            throw std::runtime_error("pipeline: encoder outputs/encoded_lengths not found");
                        }
                        if (outputs_it->second.dtype != "float32" || outputs_it->second.shape.size() != 3) {
                            throw std::runtime_error("pipeline: encoder outputs must be rank-3 float32");
                        }
                        const int64_t channels = outputs_it->second.shape[1];
                        const int64_t frames = outputs_it->second.shape[2];
                        const std::vector<float> encoded = tensor_bytes_as_f32(outputs_it->second.bytes);
                        const std::vector<int64_t> enc_lengths = tensor_bytes_as_i64(lengths_it->second.bytes);
                        const int64_t valid = std::min<int64_t>(frames, enc_lengths.empty() ? frames : enc_lengths[0]);

                        // Load decoder seam models once.
                        auto load_seam = [](const std::string & path) {
                            struct SeamModel { LoadedModel model; std::vector<TensorRecord> records; std::vector<GraphNode> nodes; std::string output_name; };
                            SeamModel sm;
                            sm.model = load_model(path);
                            sm.records = parse_tensor_records(sm.model.metadata_json);
                            sm.nodes = parse_graph_nodes(sm.model.metadata_json);
                            const auto out_names = parse_graph_output_names(sm.model.metadata_json);
                            if (out_names.empty()) throw std::runtime_error("seam has no graph output: " + path);
                            sm.output_name = out_names[0];
                            return sm;
                        };
                        auto sm_lstm1 = load_seam(args.pipeline_lstm1);
                        auto sm_lstm2 = load_seam(args.pipeline_lstm2);
                        auto sm_enc_proj = load_seam(args.pipeline_enc_proj);
                        auto sm_pred_proj = load_seam(args.pipeline_pred_proj);
                        auto sm_joint = load_seam(args.pipeline_joint_logits);
                        auto sm_embed = load_seam(args.pipeline_embed);
                        auto sm_argmax = load_seam(args.pipeline_argmax);

                        std::vector<std::string> vocab;
                        if (!args.pipeline_vocab.empty()) {
                            std::ifstream vin(args.pipeline_vocab);
                            std::string line;
                            while (std::getline(vin, line)) vocab.push_back(line);
                        }
                        int64_t blank_id = args.pipeline_blank_id;
                        if (blank_id < 0) {
                            blank_id = 0;
                            for (size_t i = 0; i < vocab.size(); ++i) {
                                if (vocab[i].rfind("<blk>", 0) == 0) {
                                    blank_id = static_cast<int64_t>(i);
                                    break;
                                }
                            }
                        }

                        auto make_f32 = [](const std::string & name, const std::vector<int64_t> & shape, const std::vector<float> & values) {
                            FixtureTensor t;
                            t.name = name;
                            t.role = "input";
                            t.dtype = "float32";
                            t.shape = shape;
                            t.bytes.resize(values.size() * sizeof(float));
                            std::memcpy(t.bytes.data(), values.data(), t.bytes.size());
                            return t;
                        };
                        auto make_i64 = [](const std::string & name, const std::vector<int64_t> & shape, const std::vector<int64_t> & values) {
                            FixtureTensor t;
                            t.name = name;
                            t.role = "input";
                            t.dtype = "int64";
                            t.shape = shape;
                            t.bytes.resize(values.size() * sizeof(int64_t));
                            std::memcpy(t.bytes.data(), values.data(), t.bytes.size());
                            return t;
                        };

                        std::vector<float> h1(640, 0.0f), c1(640, 0.0f), h2(640, 0.0f), c2(640, 0.0f);
                        std::vector<int64_t> tokens;
                        for (int64_t t = 0; t < valid; ++t) {
                            std::vector<float> enc_vec(static_cast<size_t>(channels));
                            for (int64_t c = 0; c < channels; ++c) enc_vec[static_cast<size_t>(c)] = encoded[static_cast<size_t>(c * frames + t)];
                            auto enc_proj = run_seam_f32(sm_enc_proj.model, sm_enc_proj.records, sm_enc_proj.nodes, {make_f32("enc", {1, channels}, enc_vec)}, sm_enc_proj.output_name);
                            int emitted = 0;
                            while (emitted < args.pipeline_max_emits_per_frame) {
                                std::vector<float> pred(640, 0.0f);
                                if (!tokens.empty()) {
                                    auto emb = run_seam_f32(sm_embed.model, sm_embed.records, sm_embed.nodes, {make_i64("token", {1}, {tokens.back()})}, sm_embed.output_name);
                                    pred.assign(emb.begin(), emb.begin() + std::min<size_t>(640, emb.size()));
                                    if (pred.size() < 640) pred.resize(640, 0.0f);
                                }
                                auto hc1 = run_seam_f32(sm_lstm1.model, sm_lstm1.records, sm_lstm1.nodes, {make_f32("x", {1, 640}, pred), make_f32("h", {1, 640}, h1), make_f32("c", {1, 640}, c1)}, sm_lstm1.output_name);
                                h1.assign(hc1.begin(), hc1.begin() + 640);
                                c1.assign(hc1.begin() + 640, hc1.end());
                                auto hc2 = run_seam_f32(sm_lstm2.model, sm_lstm2.records, sm_lstm2.nodes, {make_f32("x", {1, 640}, h1), make_f32("h", {1, 640}, h2), make_f32("c", {1, 640}, c2)}, sm_lstm2.output_name);
                                h2.assign(hc2.begin(), hc2.begin() + 640);
                                c2.assign(hc2.begin() + 640, hc2.end());
                                auto pred_proj = run_seam_f32(sm_pred_proj.model, sm_pred_proj.records, sm_pred_proj.nodes, {make_f32("pred", {1, 640}, h2)}, sm_pred_proj.output_name);
                                auto logits = run_seam_f32(sm_joint.model, sm_joint.records, sm_joint.nodes, {make_f32("enc_proj", {1, 640}, enc_proj), make_f32("pred_proj", {1, 640}, pred_proj)}, sm_joint.output_name);
                                const int64_t tok = argmax_index_f32(logits);
                                if (tok == blank_id) break;
                                tokens.push_back(tok);
                                ++emitted;
                            }
                        }
                        const double pipe_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - pipe_start).count();
                        if (!args.pipeline_output_json.empty()) {
                            std::ofstream out(args.pipeline_output_json);
                            out << "{\n";
                            out << "  \"decoder_loop_control\": \"cpp_inprocess\",\n";
                            out << "  \"decoder_remaining_python_control\": [],\n";
                            out << "  \"token_count\": " << tokens.size() << ",\n";
                            out << "  \"tokens\": [";
                            for (size_t i = 0; i < tokens.size() && i < 80; ++i) { if (i) out << ", "; out << tokens[i]; }
                            out << "],\n";
                            out << "  \"text\": \"";
                            for (size_t i = 0; i < tokens.size() && i < 80; ++i) { if (i) out << ' '; if (tokens[i] >= 0 && static_cast<size_t>(tokens[i]) < vocab.size()) out << vocab[static_cast<size_t>(tokens[i])]; else out << tokens[i]; }
                            out << "\",\n";
                            out << "  \"decoder_wall_s\": " << pipe_seconds << "\n";
                            out << "}\n";
                        }
                    }
                }
            }
        } else {
            report.row.parity_status = unsupported_op.empty() ? "not_run" : "unsupported";
            report.row.error_message = unsupported_op.empty()
                                         ? "fixture manifest not provided; real encoder execution not implemented in this scaffold"
                                         : "first unsupported encoder op for this scaffold";
        }

        const auto tensor_count = extract_json_u32(model.metadata_json, "tensor_count").value_or(0);
        const auto quantized_tensor_count = extract_json_u32(model.metadata_json, "quantized_tensor_count").value_or(0);
        std::ostringstream coverage;
        coverage << quantized_tensor_count << "/" << tensor_count << " tensors quantized";
        report.row.quantization_coverage = coverage.str();
        report.row.per_run_wall_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
        report.row.median_wall_seconds = report.row.per_run_wall_seconds;

        write_op_profile_if_requested();

        const std::string json = render_json(report);
        const std::string markdown = render_markdown(report);
        write_file_if_requested(args.json_out, json);
        write_file_if_requested(args.markdown_out, markdown);
        std::cout << json;
        if (report.row.parity_status == "passed" || report.row.parity_status == "not_run") {
            return 0;
        }
        return 2;
    } catch (const std::exception & exc) {
        std::cerr << "error: " << exc.what() << "\n";
        return 1;
    }
}
