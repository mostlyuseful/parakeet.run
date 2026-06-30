#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

struct Args {
    std::string bench;
    std::string encoded_bin;
    std::string encoded_json;
    std::string encoded_lengths_bin;
    std::string vocab;
    std::string work_dir;
    std::string lstm1;
    std::string lstm2;
    std::string enc_proj;
    std::string pred_proj;
    std::string joint_logits;
    std::string embed;
    std::string argmax;
    std::string output_json;
};

std::string read_text(const std::string & path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("failed to read " + path);
    std::ostringstream ss;
    ss << in.rdbuf();
    return ss.str();
}

std::vector<int64_t> parse_shape(const std::string & text) {
    const auto pos = text.find("\"shape\"");
    if (pos == std::string::npos) throw std::runtime_error("shape not found");
    const auto lb = text.find('[', pos);
    const auto rb = text.find(']', lb);
    std::vector<int64_t> out;
    std::string cur;
    for (size_t i = lb + 1; i < rb; ++i) {
        const char c = text[i];
        if ((c >= '0' && c <= '9') || c == '-') cur.push_back(c);
        else if (!cur.empty()) {
            out.push_back(std::stoll(cur));
            cur.clear();
        }
    }
    if (!cur.empty()) out.push_back(std::stoll(cur));
    return out;
}

std::vector<float> read_f32(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("failed to read " + path);
    in.seekg(0, std::ios::end);
    const size_t bytes = static_cast<size_t>(in.tellg());
    in.seekg(0, std::ios::beg);
    std::vector<float> values(bytes / sizeof(float));
    in.read(reinterpret_cast<char *>(values.data()), static_cast<std::streamsize>(bytes));
    return values;
}

std::vector<int64_t> read_i64(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("failed to read " + path);
    in.seekg(0, std::ios::end);
    const size_t bytes = static_cast<size_t>(in.tellg());
    in.seekg(0, std::ios::beg);
    std::vector<int64_t> values(bytes / sizeof(int64_t));
    in.read(reinterpret_cast<char *>(values.data()), static_cast<std::streamsize>(bytes));
    return values;
}

void write_f32(const fs::path & path, const std::vector<float> & values) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("failed to write " + path.string());
    out.write(reinterpret_cast<const char *>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(float)));
}

void write_i64(const fs::path & path, const std::vector<int64_t> & values) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("failed to write " + path.string());
    out.write(reinterpret_cast<const char *>(values.data()), static_cast<std::streamsize>(values.size() * sizeof(int64_t)));
}

std::vector<std::string> read_vocab(const std::string & path) {
    std::ifstream in(path);
    std::vector<std::string> lines;
    std::string line;
    while (std::getline(in, line)) lines.push_back(line);
    return lines;
}

std::string q(const fs::path & p) { return "'" + p.string() + "'"; }
std::string qstr(const std::string & p) { return "'" + p + "'"; }

std::vector<float> run_ggml(
    const Args & args,
    const std::string & seam,
    const std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, fs::path>> & inputs,
    const fs::path & dir) {
    fs::create_directories(dir);
    for (const auto & input : inputs) {
        const fs::path src = std::get<3>(input);
        const fs::path dst = dir / src.filename();
        if (src != dst) {
            fs::copy_file(src, dst, fs::copy_options::overwrite_existing);
        }
    }
    std::ofstream manifest(dir / "fixture-manifest.json");
    manifest << "{\n  \"encoder_model_path\": \"\",\n  \"tensors\": [\n";
    for (size_t i = 0; i < inputs.size(); ++i) {
        const auto & [name, dtype, shape, path] = inputs[i];
        manifest << "    {\"name\": \"" << name << "\", \"role\": \"input\", \"dtype\": \"" << dtype << "\", \"shape\": [";
        for (size_t j = 0; j < shape.size(); ++j) {
            if (j) manifest << ", ";
            manifest << shape[j];
        }
        manifest << "], \"path\": \"" << path.filename().string() << "\"}" << (i + 1 == inputs.size() ? "\n" : ",\n");
    }
    manifest << "  ]\n}\n";
    manifest.close();
    const fs::path out_bin = dir / "out.bin";
    const fs::path out_json = dir / "out.json";
    const fs::path report = dir / "report.json";
    std::string cmd = qstr(args.bench) + " --model " + qstr(seam) + " --fixture-manifest " + q(dir / "fixture-manifest.json") +
        " --backend cpu --precision fp32 --dump-output-bin " + q(out_bin) + " --dump-output-json " + q(out_json) + " --json-out " + q(report) + " >/dev/null";
    const int rc = std::system(cmd.c_str());
    if (rc != 0) throw std::runtime_error("bench failed: " + cmd);
    return read_f32(out_bin.string());
}

Args parse_args(int argc, char ** argv) {
    Args a;
    auto value = [&](int & i) -> std::string {
        if (i + 1 >= argc) throw std::runtime_error("missing arg value");
        return argv[++i];
    };
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        if (k == "--bench") a.bench = value(i);
        else if (k == "--encoded-bin") a.encoded_bin = value(i);
        else if (k == "--encoded-json") a.encoded_json = value(i);
        else if (k == "--encoded-lengths-bin") a.encoded_lengths_bin = value(i);
        else if (k == "--vocab") a.vocab = value(i);
        else if (k == "--work-dir") a.work_dir = value(i);
        else if (k == "--lstm1") a.lstm1 = value(i);
        else if (k == "--lstm2") a.lstm2 = value(i);
        else if (k == "--enc-proj") a.enc_proj = value(i);
        else if (k == "--pred-proj") a.pred_proj = value(i);
        else if (k == "--joint-logits") a.joint_logits = value(i);
        else if (k == "--embed") a.embed = value(i);
        else if (k == "--argmax") a.argmax = value(i);
        else if (k == "--output-json") a.output_json = value(i);
        else throw std::runtime_error("unknown arg " + k);
    }
    return a;
}

int main(int argc, char ** argv) {
    try {
        const Args args = parse_args(argc, argv);
        fs::create_directories(args.work_dir);
        const std::vector<int64_t> enc_shape = parse_shape(read_text(args.encoded_json));
        if (enc_shape.size() != 3 || enc_shape[0] != 1) throw std::runtime_error("encoded shape must be [1,C,T]");
        const int64_t channels = enc_shape[1];
        const int64_t frames = enc_shape[2];
        const std::vector<float> encoded = read_f32(args.encoded_bin);
        const std::vector<int64_t> lengths = read_i64(args.encoded_lengths_bin);
        const int64_t valid = std::min<int64_t>(frames, lengths.empty() ? frames : lengths[0]);
        const auto vocab = read_vocab(args.vocab);

        std::vector<float> h1(640, 0.0f), c1(640, 0.0f), h2(640, 0.0f), c2(640, 0.0f);
        std::vector<int64_t> tokens;
        for (int64_t t = 0; t < valid; ++t) {
            fs::path frame_dir = fs::path(args.work_dir) / ("f" + std::to_string(t));
            fs::create_directories(frame_dir);
            std::vector<float> enc_vec(static_cast<size_t>(channels));
            for (int64_t c = 0; c < channels; ++c) enc_vec[static_cast<size_t>(c)] = encoded[static_cast<size_t>(c * frames + t)];
            write_f32(frame_dir / "enc.bin", enc_vec);
            std::vector<float> enc_proj = run_ggml(args, args.enc_proj, {{"enc", "float32", {1, channels}, frame_dir / "enc.bin"}}, frame_dir / "enc_proj");
            int emitted = 0;
            while (emitted < 10) {
                fs::path step_dir = frame_dir / ("e" + std::to_string(emitted) + "_t" + std::to_string(tokens.size()));
                fs::create_directories(step_dir);
                std::vector<float> pred(640, 0.0f);
                if (!tokens.empty()) {
                    write_i64(step_dir / "token.bin", {tokens.back()});
                    pred = run_ggml(args, args.embed, {{"token", "int64", {1}, step_dir / "token.bin"}}, step_dir / "embed");
                }
                write_f32(step_dir / "x.bin", pred);
                write_f32(step_dir / "h1.bin", h1);
                write_f32(step_dir / "c1.bin", c1);
                auto hc1 = run_ggml(args, args.lstm1, {{"x", "float32", {1,640}, step_dir / "x.bin"}, {"h", "float32", {1,640}, step_dir / "h1.bin"}, {"c", "float32", {1,640}, step_dir / "c1.bin"}}, step_dir / "lstm1");
                h1.assign(hc1.begin(), hc1.begin() + 640);
                c1.assign(hc1.begin() + 640, hc1.end());
                write_f32(step_dir / "h1out.bin", h1);
                write_f32(step_dir / "h2.bin", h2);
                write_f32(step_dir / "c2.bin", c2);
                auto hc2 = run_ggml(args, args.lstm2, {{"x", "float32", {1,640}, step_dir / "h1out.bin"}, {"h", "float32", {1,640}, step_dir / "h2.bin"}, {"c", "float32", {1,640}, step_dir / "c2.bin"}}, step_dir / "lstm2");
                h2.assign(hc2.begin(), hc2.begin() + 640);
                c2.assign(hc2.begin() + 640, hc2.end());
                write_f32(step_dir / "h2out.bin", h2);
                auto pred_proj = run_ggml(args, args.pred_proj, {{"pred", "float32", {1,640}, step_dir / "h2out.bin"}}, step_dir / "pred_proj");
                write_f32(step_dir / "enc_proj.bin", enc_proj);
                write_f32(step_dir / "pred_proj.bin", pred_proj);
                auto logits = run_ggml(args, args.joint_logits, {{"enc_proj", "float32", {1,640}, step_dir / "enc_proj.bin"}, {"pred_proj", "float32", {1,640}, step_dir / "pred_proj.bin"}}, step_dir / "joint");
                write_f32(step_dir / "logits.bin", logits);
                auto tok_f = run_ggml(args, args.argmax, {{"logits", "float32", {1,13088}, step_dir / "logits.bin"}}, step_dir / "argmax");
                const int64_t tok = static_cast<int64_t>(tok_f.empty() ? 0.0f : tok_f[0]);
                if (tok == 0) break;
                tokens.push_back(tok);
                ++emitted;
            }
        }
        std::ofstream out(args.output_json);
        out << "{\n  \"decoder_loop_control\": \"cpp\",\n  \"token_count\": " << tokens.size() << ",\n  \"tokens\": [";
        for (size_t i = 0; i < tokens.size() && i < 80; ++i) {
            if (i) out << ", ";
            out << tokens[i];
        }
        out << "],\n  \"text\": \"";
        for (size_t i = 0; i < tokens.size() && i < 80; ++i) {
            if (i) out << ' ';
            if (tokens[i] >= 0 && static_cast<size_t>(tokens[i]) < vocab.size()) out << vocab[static_cast<size_t>(tokens[i])];
            else out << tokens[i];
        }
        out << "\"\n}\n";
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "decoder-loop error: " << e.what() << "\n";
        return 1;
    }
}
