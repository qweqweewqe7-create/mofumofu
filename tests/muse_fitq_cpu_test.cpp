// FITQ 1.0 reader, reference math, Muse-Glimmer tensor map and placement budgets. No GPU.
// Without arguments: synthetic files only. --files: the published checkpoint and drafters, exit code 77 when absent.
// The stream vectors are from FORMAT.md 6.8 of github.com/Morrowmake/fitq v1.0.5 (Copyright 2026 Morrowmake, CC BY 4.0).
#include "../backends/muse_glimmer/fitq_model.hpp"
#include <rdna4/plan.hpp>
#include <rdna4/tokenizer.hpp>

#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iostream>
#include <random>
#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <winioctl.h>
#endif

using namespace rdna4;
namespace fs = std::filesystem;

// A model under D:/llm-models; on Linux also where a dual boot mounts drive D, if D:/ has none.
[[maybe_unused]] static fs::path usual_model(const char* relative) {
    fs::path path = fs::path("D:/llm-models") / relative;
#ifndef _WIN32
    std::error_code ec;
    if (!fs::exists(path, ec)) path = fs::path("/mnt/d/llm-models") / relative;
#endif
    return path;
}
namespace fq = rdna4::fitq;

namespace {
constexpr Bytes GiB = 1024 * MiB;
#define REQUIRE(...) do { if (!(__VA_ARGS__)) throw std::runtime_error( \
    "line " + std::to_string(__LINE__) + ": " #__VA_ARGS__); } while (false)

using Blob = std::vector<std::uint8_t>;

template<class F> std::string error_of(F&& f) {
    try { f(); } catch (const std::exception& e) { return e.what(); }
    return {};
}
void expect_error(const std::string& got, std::string_view part, int line) {
    if (got.find(part) == std::string::npos)
        throw std::runtime_error("line " + std::to_string(line) + ": expected an error with \"" + std::string(part) + "\", got \"" + got + "\"");
}
#define REJECTS(part, ...) expect_error(error_of([&] { __VA_ARGS__; }), part, __LINE__)

struct Folder {
    fs::path path;
    explicit Folder(const char* name)
        : path(fs::temp_directory_path() / (std::string("mofu-fitq-") + name + "-" +
               std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))) { fs::create_directories(path); }
    ~Folder() { std::error_code ec; fs::remove_all(path, ec); }
};

void write_file(const fs::path& p, std::string_view bytes) {
    std::ofstream f(p, std::ios::binary);
    f.write(bytes.data(), std::streamsize(bytes.size()));
    REQUIRE(f.good());
}

// ---- writer for test files ----

std::string hash_text(std::string_view s) { return fq::sha256({reinterpret_cast<const std::uint8_t*>(s.data()), s.size()}); }

struct Writer {
    struct Record {
        std::map<std::string, std::string> fields; // Raw JSON.
        std::map<std::string, Bytes> sizes;
        std::map<std::string, Blob> data;          // Empty: a sparse file without payload.
    };
    std::map<std::string, Record> records;
    std::map<std::string, std::string> meta{{"names", R"({"embedding":"embed","experts":"mlp.experts","head":"lm_head.weight","layers":"layers."})"},
                                            {"partial", "null"}, {"snapshot", "\"1.0\""}};
    std::function<void(std::string&)> edit;     // On the tensors text, before hashing and signing.
    std::function<void(std::string&)> unsigned_edit; // On the final header text.

    static std::string shape(std::initializer_list<Bytes> d) {
        std::string s = "[";
        for (const auto v : d) s += (s.size() > 1 ? "," : "") + std::to_string(v);
        return s + "]";
    }
    Record& add(const std::string& name, const char* kind, std::initializer_list<Bytes> dims) {
        auto& r = records[name];
        r.fields = {{"kind", std::string("\"") + kind + "\""}, {"layer", "-1"}, {"role", "\"test\""}, {"shape", shape(dims)}};
        return r;
    }
    void signs(const std::string& name, Bytes n, unsigned block, Blob bits = {}) {
        auto& r = add(name, "signs", {n});
        r.fields["n"] = std::to_string(n);
        r.fields["block"] = std::to_string(block);
        r.sizes["bits"] = 4 * ((n + 31) / 32);
        if (!bits.empty()) r.data["bits"] = std::move(bits);
    }
    static void code_fields(Record& r, const fq::CodeType& c, const char* unit) {
        char centre[32];
        std::snprintf(centre, sizeof centre, "%.12g", c.centre256 / 256.0);
        std::string text = centre;
        if (text.find('.') == std::string::npos) text += ".0";
        r.fields["centre"] = text;
        r.fields["unit"] = unit;
        r.fields["code"] = "\"" + std::string(c.name) + "\"";
        r.fields["effort"] = "\"1x\"";
        r.fields["L"] = std::to_string(c.L);
        r.fields["kS"] = std::to_string(c.kS);
        r.fields["V"] = "4";
    }
    // code null: plain8.
    Record& matrix(const std::string& name, const char* code, Bytes N, Bytes K, unsigned in, unsigned out, const std::string& sign,
                   const char* unit = "0.125") {
        auto& r = add(name, code ? "packed" : "plain8", {N, K});
        if (code) code_fields(r, *fq::find_code(code), unit);
        r.fields["rot_in"] = std::to_string(in);
        r.fields["rot_out"] = std::to_string(out);
        r.fields["sign_in"] = sign.empty() ? "null" : "\"" + sign + "\"";
        r.sizes[code ? "streams" : "u8"] = code ? N / 16 * (K / 16) * 4 * fq::find_code(code)->words() : N * K;
        r.sizes["s_row"] = 2 * N;
        if (out > 1) r.sizes["out_signs"] = 4 * ((N + 31) / 32);
        return r;
    }
    void exact(const std::string& name, std::initializer_list<Bytes> dims) {
        auto& r = add(name, "exact", dims);
        r.fields["dtype"] = "\"BF16\"";
        Bytes n = 2;
        for (const auto d : dims) n *= d;
        r.sizes["data"] = n;
    }
    static std::string object(const std::map<std::string, std::string>& fields) {
        std::string s = "{";
        for (const auto& [k, v] : fields) s += (s.size() > 1 ? ",\"" : "\"") + k + "\":" + v;
        return s + "}";
    }
    static void blank_signature(std::string& text, std::string value) {
        const auto at = text.find("\"signature\":\"") + 13;
        text.replace(at, 64, value);
    }

    fs::path write(const fs::path& path) const {
        Bytes end = 0;
        std::map<std::string, std::string> tensors, hashes;
        std::vector<std::pair<Bytes, const Blob*>> payload;
        for (const auto& [name, r] : records) {
            std::map<std::string, std::string> parts;
            Blob all;
            for (const auto& [part, bytes] : r.sizes) {
                const Bytes at = (end + 63) / 64 * 64;
                parts[part] = "[" + std::to_string(at) + "," + std::to_string(bytes) + "]";
                end = at + bytes;
                if (const auto it = r.data.find(part); it != r.data.end()) {
                    payload.push_back({at, &it->second});
                    all.insert(all.end(), it->second.begin(), it->second.end());
                }
            }
            auto fields = r.fields;
            fields["parts"] = object(parts);
            tensors[name] = object(fields);
            hashes[name] = "\"" + fq::sha256(all) + "\"";
        }
        auto tensor_text = object(tensors);
        if (edit) edit(tensor_text);
        auto m = meta;
        m["tensor_sha256"] = object(hashes);
        m["weights_sha256"] = "\"" + hash_text("{\"tensor_sha256\":" + object(hashes) + ",\"tensors\":" + tensor_text + "}") + "\"";
        m["signature"] = "\"" + std::string(64, '0') + "\"";
        std::string text = "{\"format\":\"FITQ\",\"meta\":" + object(m) + ",\"tensors\":" + tensor_text + ",\"version\":1}";
        blank_signature(text, hash_text(text));
        if (unsigned_edit) unsigned_edit(text);
        while ((16 + text.size()) % 64) text += ' ';
        std::string head = "FITQ";
        const std::uint32_t version = 1;
        const std::uint64_t length = text.size();
        head.append(reinterpret_cast<const char*>(&version), 4).append(reinterpret_cast<const char*>(&length), 8);
        write_file(path, head + text);
#ifdef _WIN32
        // The full-size layouts have no payload: keep them from taking disk space.
        if (const auto f = CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, OPEN_EXISTING, 0, nullptr); f != INVALID_HANDLE_VALUE) {
            DWORD n;
            DeviceIoControl(f, FSCTL_SET_SPARSE, nullptr, 0, nullptr, 0, &n, nullptr);
            CloseHandle(f);
        }
#endif
        fs::resize_file(path, 16 + length + end);
        std::fstream f(path, std::ios::binary | std::ios::in | std::ios::out);
        for (const auto& [at, bytes] : payload) {
            f.seekp(std::streamoff(16 + length + at));
            f.write(reinterpret_cast<const char*>(bytes->data()), std::streamsize(bytes->size()));
        }
        REQUIRE(f.good());
        return path;
    }
};

Blob random_bytes(std::mt19937& rng, std::size_t n) {
    Blob b(n);
    for (auto& v : b) v = std::uint8_t(rng());
    return b;
}
Blob scales(std::mt19937& rng, std::size_t n) {
    Blob b(2 * n);
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint16_t h = std::uint16_t(0x3000 + rng() % 0x0800); // 0.125 .. 0.5
        std::memcpy(b.data() + 2 * i, &h, 2);
    }
    return b;
}
void fill(Writer& w, std::mt19937& rng) {
    for (auto& [name, r] : w.records)
        for (const auto& [part, bytes] : r.sizes)
            r.data[part] = part == "s_row" || part == "scale" ? scales(rng, std::size_t(bytes / 2)) : random_bytes(rng, std::size_t(bytes));
}

// ---- streams ----

std::vector<std::uint32_t> xorshift_words(std::size_t n) {
    std::uint32_t x = 0x12345678;
    std::vector<std::uint32_t> w(n);
    for (auto& v : w) x ^= x << 13, x ^= x >> 17, x ^= x << 5, v = x;
    return w;
}

void test_streams() {
    REQUIRE(fq::code_types().size() == 7 && !fq::find_code("t7") && !fq::find_code("T4"));
    struct Tile { const char* code; std::uint32_t unit, sum, check; std::array<std::uint8_t, 8> q; std::array<std::uint32_t, 8> w; };
    const Tile tiles[] = {
        {"t2", 0x3C99E99B, 32953, 0x0043D88E, {18,167,117,147,24,207,108,84},
         {0xBF2DADD8,0x3E824B99,0xBD6FEDC0,0x3E045C8C,0xBF240FD8,0x3F014321,0xBDEB5EDD,0xBE87C7B6}},
        {"t2p5", 0x3CA84241, 31815, 0x003F11F1, {148,86,115,106,90,81,219,165},
         {0x3E17B545,0xBE8D6D5D,0xBD9F2EBE,0xBE0EAC46,0xBE7ED16F,0xBE9EF32B,0x3F22568A,0x3E876E60}},
        {"t3", 0x3CAB35F1, 33981, 0x0040FF36, {246,172,230,149,124,140,148,104},
         {0x3F5553CD,0x3EA2C4EE,0x3F38CC96,0x3E21806D,0xBC8664F3,0x3DC2A06B,0x3E1A5E9F,0xBE1F70A7}},
        {"t3p5", 0x3E14F4B8, 5395, 0x000A6906, {6,14,24,21,13,13,39,31},
         {0xBF3A2642,0xBEADBD4F,0x3E14EB69,0x00000000,0xBEC68F36,0xBEC68F36,0x3F5F611D,0x3EF83304}},
        {"t4", 0x3DF62ACF, 7444, 0x000E8E63, {32,31,20,36,16,31,45,43},
         {0x3E0F8FFF,0x3DCD16DA,0xBEAE536D,0x3E99D124,0xBF002E49,0x3DCD16DA,0x3F2932DA,0x3F14B092}},
        {"t5", 0x3D073D59, 29464, 0x00395CEA, {110,134,108,163,78,108,139,131},
         {0xBD4ACF58,0x3E5BB5F4,0xBD92794E,0x3F089D72,0xBECDA073,0xBD92794E,0x3E8A05FF,0x3E39E8BB}},
        {"t6", 0x3D16A4F8, 29236, 0x0038D490, {102,110,116,167,91,120,156,160},
         {0xBE03C81C,0xBCFB0341,0x3D2FB57B,0x3F2B009E,0xBE86EB59,0x3DBC4270,0x3F087CF8,0x3F1509EF}},
    };
    const auto summary = [](std::span<const std::uint8_t> q) {
        std::uint32_t sum = 0, check = 0;
        for (std::size_t p = 0; p < q.size(); ++p) sum += q[p], check += std::uint32_t(p + 1) * q[p];
        return std::pair{sum, check};
    };
    for (const auto& v : tiles) {
        const auto& c = *fq::find_code(v.code);
        const auto words = xorshift_words(c.words());
        std::array<std::uint8_t, 256> q{};
        fq::decode_ring(c, words.data(), 256, q.data());
        REQUIRE(summary(q) == std::pair{v.sum, v.check});
        REQUIRE(std::equal(v.q.begin(), v.q.end(), q.begin()));
        // The same tile as the first row of a matrix, down to the last bit of the weights.
        fq::Matrix m;
        m.info.kind = fq::Kind::Packed;
        m.info.code = &c;
        m.info.shape = {16, 16};
        m.info.unit = std::bit_cast<float>(v.unit);
        m.data.resize(4 * words.size());
        std::memcpy(m.data.data(), words.data(), m.data.size());
        for (int i = 0; i < 16; ++i) m.scale.insert(m.scale.end(), {0x55, 0x35});
        std::array<float, 16> row{};
        fq::fitq_dequant_row(m, 0, row);
        for (int i = 0; i < 8; ++i) REQUIRE(std::bit_cast<std::uint32_t>(row[i]) == v.w[i]);
        for (std::size_t r = 0; r < 16; ++r) {
            std::array<std::uint8_t, 16> codes{};
            fq::fitq_codes_row(m, r, codes);
            REQUIRE(std::equal(codes.begin(), codes.end(), q.begin() + std::ptrdiff_t(16 * r)));
        }
        const std::vector<std::uint32_t> zero(c.words());
        fq::decode_ring(c, zero.data(), 256, q.data());
        REQUIRE(summary(q).first == 0);
    }
    struct Ring { const char* code; std::size_t n; std::vector<std::uint32_t> words; std::uint32_t sum, check; };
    const auto prefix = [](std::size_t n, std::uint32_t last_mask = 0xffffffff, std::size_t at = 0) {
        auto w = xorshift_words(n);
        w[at ? at : n - 1] &= last_mask;
        return w;
    };
    const Ring rings[] = {
        {"t2p5", 160, {0xF41BFF65,0xF514495E,0xFBC95F61,0xD487F913,0x5F1414E1,0x6C831E85,0xE5249CAC,0xA095D974,
                       0x6CD1C189,0xC8F9B4D9,0x323F96E8,0xDCBC25B9,0x596E0000}, 20388, 0x00199276},
        {"t2p5", 32, prefix(3, 0xffff0000), 3584, 0x0000DE96},
        {"t3", 160, {0xECDB3505,0xC501D738,0x0333B1AB,0xD5DB8E28,0x27C558C7,0x17622B89,0x10777280,0x3AC6BFF3,
                     0x4A2D848F,0xAD3F23F1,0x6165CD71,0xC1BBA394,0x0CE65770,0x070EBAF4,0xDA5A095C}, 20040, 0x0018BCCD},
        {"t3", 32, prefix(3), 4353, 0x00011CC9},
        {"t3p5", 160, prefix(18, 0xffff0000, 7), 3394, 0x00042672},
        {"t3p5", 32, prefix(4, 0xffff0000, 1), 633, 0x00002C29},
        {"t4", 160, prefix(20), 4656, 0x0005B47D}, {"t4", 32, prefix(4), 879, 0x000039F6},
        {"t5", 160, prefix(25), 18894, 0x00173B1B}, {"t5", 32, prefix(5), 3459, 0x0000DCD3},
        {"t6", 160, prefix(30), 18658, 0x0016F249}, {"t6", 32, prefix(6), 3540, 0x0000E2CD},
    };
    for (const auto& v : rings) {
        const auto& c = *fq::find_code(v.code);
        REQUIRE(v.words.size() == c.words(v.n));
        std::vector<std::uint8_t> q(v.n);
        fq::decode_ring(c, v.words.data(), v.n, q.data());
        REQUIRE(summary(q) == std::pair{v.sum, v.check});
    }
    std::cout << "streams: 19 FORMAT.md vectors\n";
}

// ---- rotation and products ----

void test_fwht() {
    std::mt19937 rng(1);
    std::normal_distribution<float> normal;
    for (std::size_t block : {1, 2, 16, 128, 256, 512, 4096}) {
        // Basis vectors give the rows of the Sylvester matrix.
        std::vector<float> e(block);
        const auto j = block * 5 / 7;
        e[j] = 1;
        fq::fwht_inplace(std::span<float>(e), block);
        const float unit = 1.0f / std::sqrt(float(block));
        for (std::size_t i = 0; i < block; ++i) REQUIRE(e[i] == (std::popcount(i & j) & 1 ? -unit : unit));
        std::vector<float> x(2 * block);
        for (auto& v : x) v = normal(rng);
        auto y = x;
        fq::fwht_inplace(std::span<float>(y), block);
        double before = 0, after = 0;
        for (std::size_t i = 0; i < block; ++i) before += double(x[i]) * x[i], after += double(y[i]) * y[i]; // Blocks are independent.
        REQUIRE(std::fabs(before - after) <= 1e-5 * before);
        fq::fwht_inplace(std::span<float>(y), block);
        for (std::size_t i = 0; i < x.size(); ++i) REQUIRE(std::fabs(x[i] - y[i]) < 1e-5f);
    }
    // Blocks with a rational norm are exact on integers.
    std::vector<float> x(256);
    for (std::size_t i = 0; i < x.size(); ++i) x[i] = float(int(i * 37 % 101) - 50);
    auto y = x;
    fq::fwht_inplace(std::span<float>(y), 256);
    fq::fwht_inplace(std::span<float>(y), 256);
    REQUIRE(x == y);
    REQUIRE(error_of([&] { fq::fwht_inplace(std::span<float>(x), 3); }) != "" && error_of([&] { fq::fwht_inplace(std::span<float>(x), 512); }) != "");
    REQUIRE(fq::fp16_to_fp32(0x3C00) == 1 && fq::fp16_to_fp32(0xC000) == -2 && fq::fp16_to_fp32(1) == 0x1p-24f && fq::fp16_to_fp32(0x7BFF) == 65504);
    REQUIRE(fq::bf16_to_fp32(0x3F80) == 1 && fq::bf16_to_fp32(0xBE80) == -0.25f);
}

void test_matrices() {
    Folder dir("matrix");
    std::mt19937 rng(2);
    std::normal_distribution<float> normal;
    Writer w;
    w.signs("in512", 512, 512);
    w.signs("in256", 256, 128);
    for (const auto* code : {"t2", "t2p5", "t3", "t3p5", "t4", "t5", "t6"}) {
        w.matrix(std::string("both.") + code, code, 256, 512, 512, 128, "in512");
        w.matrix(std::string("input.") + code, code, 32, 256, 128, 1, "in256");
        auto& table = w.add(std::string("table.") + code, "packedrow", {3, 416});
        Writer::code_fields(table, *fq::find_code(code), "0.125");
        table.sizes = {{"scale", 6}, {"streams", 3 * 4 * (fq::find_code(code)->words() + fq::find_code(code)->words(160))}};
    }
    w.matrix("both.plain8", nullptr, 128, 512, 512, 128, "in512");
    w.matrix("plain", nullptr, 48, 32, 1, 1, "");
    w.add("rows", "int8row", {5, 7}).sizes = {{"scale", 10}, {"u8", 35}};
    w.exact("vector", {9});
    fill(w, rng);
    // Unused bits of the short streams stay zero.
    const auto clear = [&](const char* code, std::size_t word_in_tail) {
        const auto& c = *fq::find_code(code);
        auto& s = w.records[std::string("table.") + code].data["streams"];
        const auto stride = 4 * (c.words() + c.words(160));
        for (std::size_t r = 0; r < 3; ++r) std::memset(s.data() + r * stride + 4 * (c.words() + word_in_tail), 0, 2);
    };
    clear("t2p5", 12);
    clear("t3p5", 7);
    const auto f = fq::File::open(w.write(dir.path / "m.fitq"));
    for (const auto& t : f.tensors()) f.verify(t);
    REQUIRE(f.tensors().size() == w.records.size() && f.find("nothing") == nullptr);

    for (const auto& t : f.tensors()) {
        if (!t.matrix()) continue;
        const auto m = fq::load_matrix(f, t.name);
        std::vector<float> x(m.cols()), row(m.cols());
        for (auto& v : x) v = normal(rng);
        // Codes times activation codes, with an independent sum of the epilogue in integers.
        const auto a = fq::quantize_activation(fq::rotate_input(m, x));
        std::vector<std::int32_t> dots;
        const auto rotated = fq::linear_a8_rotated(m, a, &dots);
        REQUIRE(*std::ranges::max_element(a.codes) == 127 || *std::ranges::min_element(a.codes) == -127);
        std::vector<std::uint8_t> q(m.cols());
        const int c256 = t.code ? int(t.code->centre256) : 32768;
        double error = 0, power = 0;
        const auto fp32 = fq::linear_fp32(m, x), a8 = fq::linear_a8(m, x);
        for (std::size_t r = 0; r < m.rows(); ++r) {
            fq::fitq_codes_row(m, r, q);
            fq::fitq_dequant_row(m, r, row);
            std::int64_t dot = 0, exact = 0;
            for (std::size_t k = 0; k < q.size(); ++k) dot += int(q[k]) * a.codes[k], exact += (256 * int(q[k]) - c256) * a.codes[k];
            REQUIRE(dot == dots[r]);
            std::uint16_t h;
            std::memcpy(&h, m.scale.data() + 2 * r, 2);
            const double unit = t.code ? t.unit : 1.0, scale = fq::fp16_to_fp32(h);
            const double y = double(exact) / 256 * a.scale * unit * scale;
            REQUIRE(std::fabs(rotated[r] - y) <= 1e-5 * std::fabs(y) + 1e-3);
            REQUIRE(std::fabs(row[3] - (q[3] - c256 / 256.0) * unit * scale) < 1e-5);
            // The original basis gives the same product.
            fq::original_row(m, r, row);
            double direct = 0;
            for (std::size_t k = 0; k < row.size(); ++k) direct += double(row[k]) * x[k];
            REQUIRE(std::fabs(direct - fp32[r]) <= 2e-3 + 1e-4 * std::fabs(direct));
            error += (a8[r] - direct) * (a8[r] - direct);
            power += direct * direct;
        }
        REQUIRE(error < 1e-2 * power);
    }
    // 8-bit rows (int8row, "9-bit" in the Gemma index) and rows of every code type.
    const auto rows = fq::load_matrix(f, "rows"), last = fq::load_rows(f, "rows", 4, 1);
    std::array<float, 7> all{}, one{};
    fq::fitq_dequant_row(rows, 4, all);
    fq::fitq_dequant_row(last, 0, one);
    std::uint16_t h;
    std::memcpy(&h, rows.scale.data() + 8, 2);
    REQUIRE(all == one && all[2] == float(int(rows.data[30]) - 128) * fq::fp16_to_fp32(h));
    for (const auto& c : fq::code_types()) {
        const auto t = fq::load_rows(f, "table." + std::string(c.name), 2, 1);
        std::vector<float> v(416);
        std::vector<std::uint32_t> words(c.words(160));
        std::vector<std::uint8_t> q(160);
        fq::fitq_dequant_row(t, 0, v);
        std::memcpy(words.data(), t.data.data() + 4 * c.words(), 4 * words.size());
        fq::decode_ring(c, words.data(), 160, q.data());
        std::memcpy(&h, t.scale.data(), 2);
        REQUIRE(v[256 + 159] == (float(q[159]) - c.centre()) * 0.125f * fq::fp16_to_fp32(h));
    }
    // Zero input: the floor of the peak keeps the scale finite.
    const auto zero = fq::quantize_activation(std::vector<float>(16));
    REQUIRE(zero.sum == 0 && zero.scale > 0 && std::ranges::count(zero.codes, 0) == 16);
    const auto even = fq::quantize_activation(std::vector<float>{127, 0.5f, 1.5f, 2.5f, -0.5f, -1.5f, -127});
    REQUIRE(even.codes == std::vector<std::int8_t>{127, 0, 2, 2, 0, -2, -127});
    std::vector<float> small(5);
    REJECTS("vector size", fq::fitq_dequant_row(rows, 0, small));
    REJECTS("tiles of 16", (void)fq::load_rows(f, "both.t4", 8, 16));
    REJECTS("whole matrix", fq::original_row(fq::load_rows(f, "both.t4", 0, 128), 0, std::span<float>(std::vector<float>(512).data(), 512)));
    std::cout << "matrices: all code types, plain8, int8row, packedrow against the original basis\n";
}

// ---- container ----

void test_container() {
    // SHA-256 known answers.
    REQUIRE(hash_text("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    REQUIRE(hash_text("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    REQUIRE(hash_text("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq") ==
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
    Folder dir("container");
    std::mt19937 rng(3);
    Writer good;
    good.signs("in", 256, 256);
    good.signs("odd", 40, 8);
    good.matrix("m", "t4", 128, 256, 256, 128, "in");
    good.exact("v", {3});
    fill(good, rng);
    good.records["odd"].data["bits"][5] = good.records["odd"].data["bits"][6] = good.records["odd"].data["bits"][7] = 0;
    const auto path = dir.path / "a.fitq";
    const auto read = [&] {
        std::ifstream in(path, std::ios::binary);
        return std::string(std::istreambuf_iterator<char>(in), {});
    };
    good.write(path);
    const auto bytes = read();
    {
        const auto f = fq::File::open(dir.path); // A folder with one file.
        REQUIRE(f.path() == path && f.tensors().size() == 4 && f.size() == bytes.size() && f.payload_offset() % 64 == 0);
        const auto& m = f.at("m");
        REQUIRE(m.kind == fq::Kind::Packed && m.code->name == "t4" && m.unit == 0.125f && m.rot_in == 256 && m.rot_out == 128 &&
                m.sign_in == "in" && m.data.bytes == 128 * 256 / 2 && m.scale.bytes == 256 && m.out_signs.bytes == 16);
        for (const auto& t : f.tensors()) f.verify(t);
        REQUIRE(fq::is_fitq(path) && fq::is_fitq(dir.path));
    }
    const auto raw = [&](std::string_view part, const std::function<void(std::string&)>& change) {
        auto s = bytes;
        change(s);
        write_file(path, s);
        REJECTS(part, (void)fq::File::open(path));
    };
    raw("bad magic", [](auto& s) { s[0] = 'G'; });
    raw("version 2", [](auto& s) { s[4] = 2; });
    raw("header length", [](auto& s) { s[8] += 1; });
    raw("header length", [](auto& s) { s[15] = 1; });
    raw("too short", [](auto& s) { s.resize(10); });
    raw("header length", [](auto& s) { s.resize(100); });
    raw("outside the file", [](auto& s) { s.resize(s.size() - 1); });
    raw("does not end", [](auto& s) { s += '\0'; });
    raw("signature", [](auto& s) { s.replace(s.find("\"1x\""), 4, "\"2x\""); });
    const auto payload = [&](std::string_view tensor, std::string_view part, const std::function<void(std::string&, Bytes)>& change) {
        auto s = bytes;
        write_file(path, s);
        change(s, fq::File::open(path).at(tensor).data.offset);
        write_file(path, s);
        const auto f = fq::File::open(path);
        REJECTS(part, f.verify(f.at(tensor)));
    };
    payload("m", "SHA-256", [](auto& s, Bytes at) { s[std::size_t(at) + 1000] ^= 1; });
    payload("v", "nonzero bytes", [](auto& s, Bytes at) { s[std::size_t(at) - 1] = 1; });

    const auto header = [&](std::string_view part, const std::string& from, const std::string& to) {
        auto w = good;
        w.edit = [&](std::string& s) {
            const auto at = s.find(from);
            if (at == std::string::npos) throw std::logic_error("no " + from);
            s.replace(at, from.size(), to);
        };
        w.write(path);
        REJECTS(part, (void)fq::File::open(path));
    };
    header("unknown code type t7", "\"t4\"", "\"t7\"");
    header("differs from the code type", "28.5", "28.25");
    header("not a real number", "28.5", "28");
    header("differs from the code type", "\"kS\":16", "\"kS\":20");
    header("positive FP32", "\"unit\":0.125", "\"unit\":0.0");
    header("positive FP32", "\"unit\":0.125", "\"unit\":0.1");
    header("not a real number", "\"unit\":0.125", "\"unit\":1e999");
    header("power of two", "\"rot_in\":256", "\"rot_in\":96");
    header("power of two", "\"rot_in\":256", "\"rot_in\":512");
    header("sign_in does not fit", "\"rot_in\":256", "\"rot_in\":128");
    header("sign_in does not fit", "\"sign_in\":\"in\"", "\"sign_in\":\"no\"");
    header("sign_in does not match", "\"sign_in\":\"in\"", "\"sign_in\":null");
    header("unexpected part out_signs", "\"rot_out\":128", "\"rot_out\":1");
    header("illegal shape", "\"shape\":[128,256]", "\"shape\":[120,256]");
    header("expected", "\"shape\":[128,256]", "\"shape\":[256,256]");
    header("wrong rank", "\"shape\":[128,256]", "\"shape\":[128,256,1]");
    header("nonnegative integer", "\"shape\":[128,256]", "\"shape\":[128,-256]");
    header("nonnegative integer", "\"shape\":[128,256]", "\"shape\":[128,99999999999999999999999]");
    header("size overflow", "\"shape\":[3]", "\"shape\":[4294967296,4294967296,4294967296]");
    header("unknown kind", "\"packed\"", "\"packed9\"");
    header("unknown dtype", "\"BF16\"", "\"BF17\"");
    header("unknown key", "\"effort\"", "\"effurt\"");
    header("malformed JSON", "\"effort\"", "\"code\"");
    header("misaligned, overlaps", "\"bits\":[0,", "\"bits\":[64,");
    header("n or block", "\"block\":8", "\"block\":16");
    const auto meta = [&](std::string_view part, const std::string& key, const std::string& value) {
        auto w = good;
        if (value.empty()) w.meta.erase(key); else w.meta[key] = value;
        w.write(path);
        REJECTS(part, (void)fq::File::open(path));
    };
    meta("meta.names", "names", "");
    meta("meta.names", "names", R"({"embedding":"e","experts":"x","head":"","layers":"l"})");
    meta("not part of 1.x", "stats", "{}");
    {
        auto w = good;
        // A changed weight hash under a valid signature.
        w.unsigned_edit = [](std::string& s) {
            auto& digit = s[s.find("\"weights_sha256\":\"") + 18];
            digit = digit == '0' ? '1' : '0';
            Writer::blank_signature(s, std::string(64, '0'));
            Writer::blank_signature(s, hash_text(s));
        };
        w.write(path);
        REJECTS("weights_sha256 does not match", (void)fq::File::open(path));
        w = good;
        w.unsigned_edit = [](std::string& s) { s.append(64, ' '); };
        w.write(path);
        REJECTS("padding is not minimal", (void)fq::File::open(path));
        for (const std::uint16_t h : {0x0000, 0x8000, 0x7C00, 0x7E00}) {
            w = good;
            std::memcpy(w.records["m"].data["s_row"].data() + 6, &h, 2);
            w.write(path);
            const auto f = fq::File::open(path);
            REJECTS("row scale", f.verify(f.at("m")));
        }
        w = good;
        w.records["odd"].data["bits"][5] = 1;
        w.write(path);
        const auto f = fq::File::open(path);
        REJECTS("unused sign bits", f.verify(f.at("odd")));
    }
    // Files beside the checkpoint.
    auto w = good;
    w.meta["source_files"] = R"({"a.txt":{"bytes":3,"sha256":")" + hash_text("abc") + "\"}}";
    w.write(path);
    REJECTS("missing", (void)fq::File::open(path).sidecar("a.txt"));
    write_file(dir.path / "a.txt", "abd");
    REJECTS("SHA-256", (void)fq::File::open(path).sidecar("a.txt"));
    write_file(dir.path / "a.txt", "abc");
    REQUIRE(fq::File::open(path).sidecar("a.txt") == "abc" && fq::File::open(path).sidecar("b.txt").empty());
    good.write(dir.path / "b.fitq");
    REJECTS("more than one", (void)fq::File::open(dir.path));
    REQUIRE(inspect(path).model.architecture == "fitq:unknown" && identify(inspect(path).model) == "unknown");
    std::cout << "container: malformed headers, layouts and payloads rejected\n";
}

// ---- Muse-Glimmer layouts at full size, without payload ----

constexpr const char* config_hash = "31b40c168a3f00c9ad4c4c480733b3329a11223fdd50b95d286350b3098cb30e";

std::string repeat(const std::string& s, int n, const std::string& every_fourth = {}) {
    std::string out = "[";
    for (int i = 0; i < n; ++i) out += (i ? ",\"" : "\"") + (!every_fourth.empty() && i % 4 == 3 ? every_fourth : s) + "\"";
    return out + "]";
}

Writer muse_t4() {
    Writer w;
    const std::string root = "model.language_model.";
    w.meta["names"] = R"({"embedding":")" + root + R"(embed_tokens.weight","experts":"mlp.experts","head":"lm_head.weight","layers":")" + root + R"(layers."})";
    w.meta["model"] = std::string(R"({"config":{"text_config":{"final_logit_softcapping":20.0,"head_dim":128,"hidden_size":6656,"intermediate_size":19968,"layer_types":)") +
        repeat("sliding_attention", 52, "full_attention") +
        R"(,"max_position_embeddings":1048576,"num_attention_heads":32,"num_hidden_layers":52,"num_key_value_heads":2,"output_multiplier":0.19611613513818404,)"
        R"("post_norm_eps":1e-08,"qk_scale_factor":3.87,"rms_norm_eps":1e-05,"rope_parameters":{"rope_theta":500000.0},"sliding_window":2048,"vocab_size":202048}},"config_sha256":")" +
        config_hash + R"(","model_type":"muse_glimmer"})";
    const auto in = [](int l, const char* m) { return "L" + std::to_string(l) + ".in." + m; };
    w.signs("HEAD.in.lm_head", 6656, 512);
    w.matrix("lm_head.weight", "t4", 202048, 6656, 512, 1, "HEAD.in.lm_head");
    w.exact(root + "embed_tokens.weight", {202048, 6656});
    w.exact(root + "norm.weight", {6656});
    for (int l = 0; l < 52; ++l) {
        const auto p = root + "layers." + std::to_string(l) + ".";
        const bool wide_o = (l >= 17 && l <= 38) || (l >= 40 && l <= 44) || l == 46 || (l >= 48 && l <= 51);
        const bool wide_up = l == 22 || l == 29 || l == 34 || (l >= 38 && l <= 45);
        w.signs(in(l, "self_attn.q_proj"), 6656, 512);
        w.signs(in(l, "self_attn.o_proj"), 4096, 4096);
        w.signs(in(l, "mlp.gate_proj"), 6656, 512);
        w.signs(in(l, "mlp.down_proj"), 19968, 512);
        const auto q = in(l, "self_attn.q_proj"), g = in(l, "mlp.gate_proj");
        w.matrix(p + "self_attn.q_proj.weight", l == 40 ? "t5" : "t4", 4096, 6656, 512, 128, q);
        w.matrix(p + "self_attn.gate_proj.weight", "t4", 4096, 6656, 512, 128, q);
        w.matrix(p + "self_attn.k_proj.weight", "t5", 256, 6656, 512, 128, q);
        w.matrix(p + "self_attn.v_proj.weight", "t5", 256, 6656, 512, 128, q);
        w.matrix(p + "self_attn.o_proj.weight", wide_o ? "t5" : "t4", 6656, 4096, 4096, 128, in(l, "self_attn.o_proj"));
        w.matrix(p + "mlp.gate_proj.weight", "t4", 19968, 6656, 512, 128, g);
        w.matrix(p + "mlp.up_proj.weight", wide_up ? "t5" : "t4", 19968, 6656, 512, 128, g);
        w.matrix(p + "mlp.down_proj.weight", "t4", 6656, 19968, 512, 128, in(l, "mlp.down_proj"));
        for (const auto* n : {"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"})
            w.exact(p + n + ".weight", {6656});
    }
    return w;
}

Writer muse_drafter(int layers, Bytes ff, const std::string& target_hash = config_hash) {
    Writer w;
    w.meta["drafter"] = std::string(R"({"source":{"config":{"architectures":["DFlash2DraftModel"],"dflash_config":{"block_size":16,"conv_group_size":16,)"
        R"("conv_kernel_size":2,"mask_token_id":201818,"selector_rank":256,"selector_top_k":16,"target_layer_ids":[1,13,25,37,49]},)"
        R"("head_dim":128,"hidden_size":6656,"intermediate_size":)") + std::to_string(ff) + R"(,"is_causal":false,"layer_types":)" +
        repeat("sliding_attention", layers) + R"(,"num_attention_heads":32,"num_hidden_layers":)" + std::to_string(layers) +
        R"(,"num_key_value_heads":8,"num_target_layers":52,"rms_norm_eps":1e-05,"rope_parameters":{"rope_theta":500000.0},"sliding_window":2048,"vocab_size":202048}},)"
        R"("target":{"config_sha256":")" + target_hash + R"(","model_type":"muse_glimmer"}})";
    const auto linear = [&](const std::string& name, Bytes N, Bytes K) {
        const auto block = unsigned(K & (~K + 1));
        w.signs("DRAFT.in." + name, K, block);
        w.matrix(name + ".weight", "t2", N, K, block, 1, "DRAFT.in." + name);
    };
    linear("fc", 6656, 33280);
    w.exact("hidden_norm.weight", {6656});
    w.exact("norm.weight", {6656});
    w.matrix("candidate_selector.hidden_projection.weight", nullptr, 256, 6656, 1, 1, "");
    w.matrix("candidate_selector.predecessor_codebook", nullptr, 202048, 256, 1, 1, "");
    w.matrix("candidate_selector.successor_codebook", nullptr, 202048, 256, 1, 1, "");
    for (int l = 0; l < layers; ++l) {
        const auto p = "layers." + std::to_string(l) + ".";
        for (const auto* c : {"attention_conv", "mlp_conv"}) {
            w.exact(p + c + ".base_kernel", {2, 2, 6656});
            w.matrix(p + c + ".kernel_projection.weight", nullptr, 1664, 6656, 1, 1, "");
        }
        w.exact(p + "input_layernorm.weight", {6656});
        w.exact(p + "post_attention_layernorm.weight", {6656});
        w.exact(p + "self_attn.q_norm.weight", {128});
        w.exact(p + "self_attn.k_norm.weight", {128});
        linear(p + "self_attn.q_proj", 4096, 6656);
        linear(p + "self_attn.k_proj", 1024, 6656);
        linear(p + "self_attn.v_proj", 1024, 6656);
        linear(p + "self_attn.o_proj", 6656, 4096);
        linear(p + "mlp.gate_proj", ff, 6656);
        linear(p + "mlp.up_proj", ff, 6656);
        linear(p + "mlp.down_proj", 6656, ff);
    }
    return w;
}

HardwareProfile machine(std::initializer_list<Bytes> net) {
    HardwareProfile h{};
    h.total_ram = 64 * GiB;
    h.available_ram = 50 * GiB;
    for (const auto n : net) {
        GpuInfo g{};
        g.hip_ordinal = int(h.gpus.size());
        g.arch = h.gpus.empty() ? "gfx1201" : "gfx1200";
        g.display_known = true;
        g.vram_total = 16 * GiB;
        g.vram_free = n + 256 * MiB; // The driver headroom of the planner.
        h.gpus.push_back(g);
    }
    return h;
}

struct Drafts { std::optional<MuseDrafterCost> none, l5, l3, gguf; };

UserRequest request(unsigned context, const std::optional<MuseDrafterCost>& draft) {
    UserRequest u;
    u.context = context;
    u.muse_drafter = draft;
    if (draft) u.draft_path = "drafter";
    return u;
}

void check_plan(const PlacementPlan& p) {
    REQUIRE(p.runnable && !p.shortfall);
    for (std::size_t i = 0; i < p.budget.gpu_ids.size(); ++i)
        REQUIRE(p.budget.gpu_weights[i] + p.budget.gpu_kv[i] + p.budget.gpu_scratch[i] <= p.budget.gpu_available[i]);
}

constexpr Bytes target_bytes = 13584769792, l5_bytes = 753511680, l3_bytes = 325324288, gguf_bytes = 1664005120;
constexpr Bytes nets[] = {31 * GiB / 2, 15 * GiB, 29 * GiB / 2, 14 * GiB}; // Headless, tighter, display, tight display.

void test_budgets(const WeightIndex& t4, const Drafts& d, bool print) {
    REQUIRE(identify(t4.model) == "muse-glimmer-30b" && t4.fitq && max_context(t4) == 1048576);
    const auto cfg = mg::fitq_config(*t4.fitq);
    REQUIRE(cfg.n_swa_layers() == 39 && !cfg.is_swa_layer(3) && cfg.is_swa_layer(50) && cfg.logit_scale == 0.1961161345243454f);
    const auto whole = mg::fitq_target_bytes(*t4.fitq, cfg, mg::MuseTPPlan::make_single(cfg).rank[0]);
    REQUIRE(whole.gpu() == target_bytes && whole.host == 2689662976);
    REQUIRE(whole.streams == 13571637248 && whole.scales == 6847232 && whole.exact == 5564416 && whole.out_signs == 452608 &&
            whole.in_signs == 267264 && whole.constants == 1024);
    REQUIRE(d.l5->gpu == l5_bytes && d.l5->host == 104256768 && d.l5->layers == 5 && d.l5->fitq);
    REQUIRE(d.l3->gpu == l3_bytes && d.l3->host == 104256768 && d.l3->layers == 3);
    REQUIRE(d.gguf->gpu == gguf_bytes && d.gguf->host == 206897152 && !d.gguf->fitq);

    struct Case { const char* name; const std::optional<MuseDrafterCost>& draft; unsigned fit[4]; };
    const Case cases[] = {
        {"GGUF 5L", d.gguf, {133120, 57344, 0, 0}},
        {"FITQ 5L", d.l5, {261888, 186112, 110080, 34048}},
        {"FITQ 3L", d.l3, {322560, 246528, 170752, 94720}},
    };
    for (const auto& c : cases) {
        for (int i = 0; i < 4; ++i) {
            const auto p = make_plan(machine({nets[i]}), nullptr, t4, request(8192, c.draft));
            const auto& m = std::get<MusePlan>(p.backend);
            REQUIRE(m.fitq && !m.tp2 && p.budget.gpu_available[0] == nets[i] && p.budget.gpu_weights[0] == target_bytes + c.draft->gpu &&
                    p.budget.gpu_scratch[0] == 384 * MiB && m.draft_vram_bytes == c.draft->gpu);
            REQUIRE(p.budget.gpu_kv[0] == 544 * (Bytes(13) * 8192 + 39 * 2304) || p.shortfall);
            REQUIRE(p.budget.host_weights == 2689662976 + c.draft->host);
            REQUIRE(!m.fit_ctx || m.max_batch == 256);
            if (print) std::cout << "  " << c.name << " net " << double(nets[i]) / double(GiB) << " GiB: fixed "
                                 << p.budget.gpu_weights[0] + p.budget.gpu_scratch[0] << " bytes, up to " << m.fit_ctx << " tokens\n";
            REQUIRE(m.fit_ctx == c.fit[i]);
            REQUIRE(p.runnable == (c.fit[i] >= 8192));
            if (!c.fit[i]) continue;
            const auto longest = make_plan(machine({nets[i]}), nullptr, t4, request(c.fit[i], c.draft));
            check_plan(longest);
            REQUIRE(std::get<MusePlan>(longest.backend).max_batch == 256);
            auto fixed = request(c.fit[i] + 256, c.draft);
            fixed.max_batch = 256;
            const auto beyond = make_plan(machine({nets[i]}), nullptr, t4, fixed);
            REQUIRE(std::get<MusePlan>(beyond.backend).max_batch < 256 || beyond.shortfall);
        }
    }
    // 256K with the 5-layer drafter fits a headless card with a smaller prompt chunk.
    const auto full = make_plan(machine({nets[0]}), nullptr, t4, request(262144, d.l5));
    check_plan(full);
    REQUIRE(std::get<MusePlan>(full.backend).max_batch == 128);
    // Without a drafter its slab is free too.
    const auto alone = make_plan(machine({nets[3]}), nullptr, t4, request(131072, d.none));
    check_plan(alone);
    REQUIRE(alone.budget.gpu_scratch[0] == 256 * MiB && alone.gpu_weights == target_bytes);
    // A large batch request is cut to the chunk the slabs hold.
    auto large = request(32768, d.l5);
    large.max_batch = 1024;
    REQUIRE(std::get<MusePlan>(make_plan(machine({nets[0]}), nullptr, t4, large).backend).max_batch == 256);
    // The display reserve of the planner on a monitor-attached 9070 XT.
    auto desk = machine({15 * GiB});
    desk.gpus[0].drives_display = desk.gpus[0].wddm_known = true;
    desk.gpus[0].vram_free = 16150 * MiB;
    desk.gpus[0].wddm_budget = 15800 * MiB;
    desk.gpus[0].wddm_usage = 64 * MiB;
    const auto display = make_plan(desk, nullptr, t4, request(49152, d.l5));
    check_plan(display);
    REQUIRE(display.budget.gpu_available[0] == (15736 - 1280) * MiB);

    // Two cards: one is enough for 32K, both for long contexts or on request.
    const auto dual = machine({nets[0], nets[0]});
    auto p = make_plan(dual, nullptr, t4, request(32768, d.l5));
    check_plan(p);
    REQUIRE(!std::get<MusePlan>(p.backend).tp2 && std::get<MusePlan>(p.backend).dev_large == 0);
    for (const auto* draft : {&d.none, &d.l5, &d.l3, &d.gguf}) {
        auto u = request(524288, *draft);
        p = make_plan(dual, nullptr, t4, u);
        check_plan(p);
        const auto& m = std::get<MusePlan>(p.backend);
        REQUIRE(m.tp2 && m.dev_small == 1 && m.dev_large == 0 && m.ratio_small >= 1.0 / 3 && m.ratio_small <= 0.5 && m.fit_ctx >= 524288);
        u.context = 32768;
        u.secondary = 1;
        p = make_plan(machine({nets[2], nets[0]}), nullptr, t4, u);
        check_plan(p);
        REQUIRE(std::get<MusePlan>(p.backend).tp2);
        // Shards add up to the model plus what both ranks keep.
        const auto sum = p.budget.gpu_weights[0] + p.budget.gpu_weights[1] - (*draft ? (*draft)->gpu : 0);
        REQUIRE(sum > target_bytes && sum < target_bytes + 1100 * MiB);
        REQUIRE(p.budget.gpu_scratch[0] == 256 * MiB && p.budget.gpu_scratch[1] == (*draft ? 384 : 256) * MiB);
    }
    p = make_plan(dual, nullptr, t4, request(1048576, d.none));
    check_plan(p);
    REQUIRE(std::get<MusePlan>(p.backend).tp2);
    // A split that cuts a rotation block is refused.
    for (const mg::MuseRankShard& shard : {mg::MuseRankShard{0, 8, 0, 6400, 0, 256}, mg::MuseRankShard{0, 8, 256, 6656, 0, 256},
                                           mg::MuseRankShard{0, 8, 0, 6656, 0, 264}})
        REJECTS("cuts a rotation block", (void)mg::fitq_target_bytes(*t4.fitq, cfg, shard));

    // Q8_0 and FP16 cache around the window.
#ifdef _WIN32
    const auto set_env = [](const char* v) { _putenv_s("MOFU_MUSE_KV_Q8", v); };
#else
    const auto set_env = [](const char* v) { *v ? setenv("MOFU_MUSE_KV_Q8", v, 1) : unsetenv("MOFU_MUSE_KV_Q8"); };
#endif
    for (const Bytes row : {544, 1024}) {
        set_env(row == 1024 ? "0" : "");
        for (const unsigned c : {2047u, 2048u, 2049u, 2303u, 2304u, 2305u}) {
            const auto at = make_plan(machine({nets[0]}), nullptr, t4, request(c, d.l3));
            REQUIRE(at.budget.gpu_kv[0] == row * (Bytes(13) * c + 39 * std::min(c, 2304u)));
        }
    }
    set_env("");

    // The GGUF target prices its drafter too: beside it only on two cards.
    WeightIndex gguf;
    gguf.model = {"muse-glimmer", 52, 6656};
    gguf.bytes = 15684000000;
    REQUIRE(make_plan(machine({nets[0]}), nullptr, gguf, request(8192, d.none)).runnable);
    const auto beside = make_plan(machine({nets[0]}), nullptr, gguf, request(8192, d.gguf));
    REQUIRE(!beside.runnable && std::get<MusePlan>(beside.backend).draft_vram_bytes == gguf_bytes);
    p = make_plan(dual, nullptr, gguf, request(8192, d.gguf));
    check_plan(p);
    REQUIRE(std::get<MusePlan>(p.backend).tp2 && !std::get<MusePlan>(p.backend).fitq);
}

void test_muse() {
    Folder dir("muse");
    const auto target = muse_t4().write(dir.path / "model.fitq");
    const auto t4 = inspect(target);
    REQUIRE(t4.tensors.size() == 836 && t4.files.front() == target);
    Drafts d;
    d.l5 = muse_drafter_cost(muse_drafter(5, 19968).write(dir.path / "5l.fitq"), t4);
    d.l3 = muse_drafter_cost(muse_drafter(3, 9984).write(dir.path / "3l.fitq"), t4);
    d.gguf = MuseDrafterCost{false, 5, gguf_bytes, 206897152};
    test_budgets(t4, d, false);

    const auto l3 = mg::fitq_drafter_config(fq::File::open(dir.path / "3l.fitq"));
    REQUIRE(l3.n_layers == 3 && l3.n_ff == 9984 && l3.target_layers == std::vector<int>{2, 14, 26, 38, 50} && l3.mask_token == 201818);
    REQUIRE(l3.tap_after_layer(4) == 49);
    REQUIRE(inspect(dir.path / "3l.fitq").model.architecture == "dflash");
    REJECTS("another target", (void)muse_drafter_cost(muse_drafter(3, 9984, std::string(64, 'a')).write(dir.path / "x.fitq"), t4));
    REJECTS("DFlash-2", (void)muse_drafter_cost(target, t4));
    {
        auto pinned = muse_drafter(3, 9984);
        auto& text = pinned.meta["drafter"];
        text.insert(text.size() - 2, ",\"weights_sha256\":\"" + std::string(64, 'b') + "\"");
        REJECTS("another quantization", (void)muse_drafter_cost(pinned.write(dir.path / "x.fitq"), t4));
    }
    // The largest activation buffers (fc of the drafter) stay inside their slab: FP32 and int8 rows plus two floats each.
    REQUIRE(Bytes(5) * mg::kFitqMaxBatch * 33280 + 8 * mg::kFitqMaxBatch + 1024 <= mg::kFitqActivationSlab);

    const std::string layer = "model.language_model.layers.7.";
    {   // Codes without kernels are refused before anything is loaded (#7).
        const auto up = [&](const char* code) {
            auto w = muse_t4();
            w.matrix(layer + "mlp.up_proj.weight", code, 19968, 6656, 512, 128, "L7.in.mlp.gate_proj");
            w.write(dir.path / "code.fitq");
            return make_plan(machine({nets[0]}), nullptr, inspect(dir.path / "code.fitq"), request(8192, d.none));
        };
        for (const auto* code : {"t2", "t5", "t6"}) REQUIRE(up(code).runnable);
        for (const auto* code : {"t2p5", "t3", "t3p5"}) {
            const auto p = up(code);
            REQUIRE(!p.runnable && p.rationale.back().find(std::string("FITQ code ") + code + " of " + layer) != std::string::npos);
        }
    }
    const auto broken = [&](std::string_view part, const std::function<void(Writer&)>& change) {
        auto w = muse_t4();
        change(w);
        w.write(dir.path / "bad.fitq");
        REJECTS(part, (void)inspect(dir.path / "bad.fitq"));
    };
    const auto replace = [](std::string& s, const std::string& a, const std::string& b) { s.replace(s.find(a), a.size(), b); };
    broken("missing tensor", [&](Writer& w) { w.records.erase(layer + "mlp.up_proj.weight"); });
    broken("unexpected tensor", [&](Writer& w) { w.exact("extra", {8}); });
    broken("wrong shape", [&](Writer& w) { w.matrix(layer + "self_attn.k_proj.weight", "t5", 512, 6656, 512, 128, "L7.in.self_attn.q_proj"); });
    broken("share their input rotation", [&](Writer& w) { w.matrix(layer + "mlp.up_proj.weight", "t4", 19968, 6656, 512, 128, "L7.in.self_attn.q_proj"); });
    broken("only some layers", [&](Writer& w) { w.meta["partial"] = R"({"layers":[0]})"; });
    broken("num_hidden_layers is 40", [&](Writer& w) { replace(w.meta["model"], "\"num_hidden_layers\":52", "\"num_hidden_layers\":40"); });
    broken("qk_scale_factor", [&](Writer& w) { replace(w.meta["model"], "3.87", "3.88"); });
    std::cout << "muse: tensor map, drafters and budgets of 15.5, 15, 14.5 and 14 GiB on one and two GPUs\n";
}

void test_tokenizer() {
    // A tiny vocabulary: the 256 bytes, "ab" and two special tokens.
    Folder dir("tokenizer");
    const auto quote = [](const std::string& s) { return json::serialize(json::Value(s)); };
    std::string vocab = "{";
    char32_t extra = 256;
    for (unsigned b = 0; b < 256; ++b) {
        const bool direct = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
        const char32_t cp = direct ? b : extra++;
        std::string piece = cp < 0x80 ? std::string(1, char(cp)) : std::string{char(0xC0 | (cp >> 6)), char(0x80 | (cp & 63))};
        vocab += (b ? "," : "") + quote(piece) + ":" + std::to_string(b);
    }
    vocab += ",\"ab\":256}";
    const std::string split = R"re([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)re";
    const auto tokenizer = [&](const std::string& pattern) {
        return R"({"added_tokens":[{"id":257,"content":"<|begin|>","special":true},{"id":258,"content":"<|end|>","special":true}],"normalizer":null,)"
               R"("pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":)" + quote(pattern) +
               R"(}},{"type":"ByteLevel"}]},"post_processor":{"single":[{"SpecialToken":{"id":"<|begin|>"}}]},)"
               R"("model":{"type":"BPE","ignore_merges":true,"vocab":)" + vocab + R"(,"merges":[["a","b"]]}})";
    };
    const std::string generation = R"({"bos_token_id":257,"eos_token_id":[258]})", chat = "{{ messages }}";
    Writer w;
    w.exact("v", {4});
    w.meta["model"] = R"({"model_type":"muse_glimmer"})";
    const auto save = [&](const std::string& tok) {
        std::string files;
        for (const auto& [name, text] : std::map<std::string, std::string>{{"chat_template.jinja", chat}, {"generation_config.json", generation}, {"tokenizer.json", tok}}) {
            write_file(dir.path / name, text);
            files += (files.empty() ? "{\"" : ",\"") + name + "\":{\"bytes\":" + std::to_string(text.size()) + ",\"sha256\":\"" + hash_text(text) + "\"}";
        }
        w.meta["source_files"] = files + "}";
        w.write(dir.path / "model.fitq");
    };
    save(tokenizer(split));
    const auto t = Tokenizer::load(dir.path);
    REQUIRE(t.vocab_size() == 259 && t.bos_id() == 257 && t.eos_id() == 258 && t.chat_template() == chat && t.architecture() == "muse-glimmer");
    REQUIRE(t.encode("ab<|end|>b") == std::vector<std::int32_t>{257, 256, 258, 'b'} && t.is_control(258) && !t.is_control(256));
    REQUIRE(t.decode(t.encode("Hallo \xEA\xB0\x80!", false)) == "Hallo \xEA\xB0\x80!");
    save(tokenizer("\\w+"));
    REJECTS("unsupported way", (void)Tokenizer::load(dir.path));
    save(tokenizer(split));
    write_file(dir.path / "tokenizer.json", tokenizer(split) + " ");
    REJECTS("tokenizer.json", (void)Tokenizer::load(dir.path));
}

// ---- the published files ----

int test_files() {
    const auto* env = std::getenv("MOFU_MUSE_FITQ_DIR");
    const fs::path root = env && *env ? fs::path(env) : usual_model("Muse-Glimmer-1.5-30B-FITQ-Lightning");
    if (!fs::exists(root / "t4" / "model.fitq")) {
        std::cout << "skipped: no " << root.string() << '\n';
        return 77;
    }
    const auto t4 = inspect(root / "t4");
    std::size_t kinds[6]{}, wide = 0;
    for (const auto& t : t4.fitq->tensors()) ++kinds[unsigned(t.kind)], wide += t.code && t.code->name == "t5";
    REQUIRE(t4.file_bytes == 16271989440 && t4.fitq->payload_offset() == 410112 && t4.tensors.size() == 836);
    REQUIRE(kinds[unsigned(fq::Kind::Packed)] == 417 && kinds[unsigned(fq::Kind::Exact)] == 210 && kinds[unsigned(fq::Kind::Signs)] == 209);
    std::cout << "t4: 417 packed (" << wide << " t5), 210 exact, 209 signs\n";
    Drafts d;
    d.gguf = MuseDrafterCost{false, 5, gguf_bytes, 206897152};
    const auto l5 = root / "drafters" / "5l-kor", l3 = root / "drafters" / "3l-kor";
    d.l5 = muse_drafter_cost(l5, t4);
    d.l3 = muse_drafter_cost(l3, t4);
    if (const auto gguf = root.parent_path() / "dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"; fs::exists(gguf)) {
        const auto cost = muse_drafter_cost(gguf, t4);
        REQUIRE(cost.gpu == gguf_bytes && cost.host == 206897152 && !cost.fitq);
    }
    REQUIRE(fq::File::open(l5).tensors().size() == 117 && fq::File::open(l3).tensors().size() == 73);
    test_budgets(t4, d, true);

    const auto tokenizer = Tokenizer::load(root / "t4");
    REQUIRE(tokenizer.vocab_size() == 202048 && tokenizer.bos_id() == 200000 && tokenizer.eos_id() == 200001);
    if (const auto gguf = root.parent_path() / "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf"; fs::exists(gguf)) {
        const auto same = Tokenizer::load(gguf);
        REQUIRE(same.chat_template() == tokenizer.chat_template() && same.architecture() == tokenizer.architecture() &&
                std::ranges::equal(same.eog_ids(), tokenizer.eog_ids()));
        for (std::int32_t i = 0; i < 202048; ++i)
            REQUIRE(same.decode_token(i) == tokenizer.decode_token(i) && same.is_control(i) == tokenizer.is_control(i));
        for (const auto* text : {"Hello, world! It's 12345 tokens.\n\n  int main() { return 0; }", "\xEC\x95\x88\xEB\x85\x95\xED\x95\x98\xEC\x84\xB8\xEC\x9A\x94 \xF0\x9F\x98\x80 caf\xC3\xA9",
                                 "<|begin_of_text|>a<|eot|>\t/path/to"})
            REQUIRE(same.encode(text) == tokenizer.encode(text));
        const std::vector<ChatMessage> messages{{"user", "Hi"}};
        REQUIRE(format_chat(same, messages) == format_chat(tokenizer, messages));
        // The GGUF converter added 1 to the four layer norms and left the final norm alone. Not bit for bit: it rounds the
        // sums to BF16, and the two files come from slightly different base weights.
        const auto g = inspect(gguf);
        const auto norm = [&](std::string_view name) {
            const auto it = std::ranges::find(g.tensors, name, &Tensor::name);
            REQUIRE(it != g.tensors.end() && it->type == 0 && it->bytes == 4 * 6656);
            std::vector<float> v(6656);
            std::ifstream f(gguf, std::ios::binary);
            f.seekg(std::streamoff(it->offset));
            REQUIRE(bool(f.read(reinterpret_cast<char*>(v.data()), 4 * 6656)));
            return v;
        };
        const auto same_norm = [&](const std::string& fitq, const std::string& name, float shift) {
            const auto m = fq::load_matrix(*t4.fitq, fitq);
            const auto expected = norm(name);
            for (std::size_t i = 0; i < expected.size(); ++i) {
                std::uint16_t h;
                std::memcpy(&h, m.data.data() + 2 * i, 2);
                REQUIRE(std::fabs(fq::bf16_to_fp32(h) + shift - expected[i]) <= (std::fabs(expected[i]) + 1) / 128);
            }
        };
        const std::string p = "model.language_model.";
        same_norm(p + "norm.weight", "output_norm.weight", 0);
        same_norm(p + "layers.9.input_layernorm.weight", "blk.9.attn_norm.weight", 1);
        same_norm(p + "layers.9.post_attention_layernorm.weight", "blk.9.post_attention_norm.weight", 1);
        same_norm(p + "layers.9.pre_feedforward_layernorm.weight", "blk.9.ffn_norm.weight", 1);
        same_norm(p + "layers.9.post_feedforward_layernorm.weight", "blk.9.post_ffw_norm.weight", 1);
        std::cout << "tokenizer, chat template and norms agree with the GGUF\n";
    }

    for (const auto& file : {root / "t4", l5, l3}) {
        const auto f = fq::File::open(file);
        const auto start = std::chrono::steady_clock::now();
        for (const auto& t : f.tensors()) f.verify(t);
        // Decode one row of every matrix: the codes stay in the range of their type.
        std::size_t matrices = 0;
        for (const auto& t : f.tensors()) {
            if (!t.matrix()) continue;
            const auto rows = fq::load_rows(f, t.name, t.rows() / 32 * 16, 16);
            std::vector<std::uint8_t> q(rows.cols());
            std::vector<float> v(rows.cols());
            fq::fitq_codes_row(rows, 5, q);
            fq::fitq_dequant_row(rows, 5, v);
            const int top = !t.code ? 255 : t.code->name == "t4" ? 57 : t.code->name == "t5" ? 229 : 255;
            REQUIRE(*std::ranges::max_element(q) <= top && std::ranges::all_of(v, [](float x) { return std::isfinite(x); }));
            ++matrices;
        }
        std::cout << f.path().parent_path().filename().string() << ": " << f.tensors().size() << " tensors match their SHA-256, " << matrices
                  << " matrices decode, " << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << " s\n";
    }
    return 0;
}
} // namespace

int main(int argc, char** argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--files") return test_files();
    test_streams();
    test_fwht();
    test_matrices();
    test_container();
    test_tokenizer();
    test_muse();
    std::cout << "muse_fitq_cpu: ok\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAILED: " << e.what() << '\n';
    return 1;
}
