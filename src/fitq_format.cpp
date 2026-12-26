#include <rdna4/fitq_format.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>

namespace rdna4::fitq {
namespace {
static_assert(std::endian::native == std::endian::little);
constexpr Bytes kMaxHeader = 256 * MiB;
constexpr Bytes kAlign = 64;

[[noreturn]] void fail(const std::string& what) { throw std::runtime_error("FITQ: " + what); }
void check(bool ok, const std::string& what) { if (!ok) fail(what); }

Bytes mul(Bytes a, Bytes b) {
    check(!a || b <= std::numeric_limits<Bytes>::max() / a, "size overflow");
    return a * b;
}
Bytes align_up(Bytes n) {
    check(n <= std::numeric_limits<Bytes>::max() - kAlign, "offset overflow");
    return (n + kAlign - 1) / kAlign * kAlign;
}

constexpr CodeType kCodes[] = {
    {"t2",   32,  8, 0, 0, false, 0, 0, 32347},
    {"t2p5", 32, 10, 0, 0, false, 0, 0, 32347},
    {"t3",   32, 12, 0, 0, false, 0, 0, 32347},
    {"t3p5", 24, 14, 6, 2, false, 1, 4, 5376},
    {"t4",   32, 16, 8, 2, true,  1, 4, 7296},
    {"t5",   32, 20, 8, 3, true,  4, 7, 29312},
    {"t6",   32, 24, 8, 4, true,  4, 3, 28800},
};

// The L bits before stream bit `end` of a circular stream of `bits` bits, most significant bit of a word first.
std::uint32_t window(const std::uint32_t* w, std::size_t bits, std::size_t end, unsigned L) {
    const std::size_t begin = (end + bits * L - L) % bits;
    if (bits % 32 == 0) {
        const std::size_t words = bits / 32, i = begin / 32;
        const std::uint64_t pair = std::uint64_t(w[i]) << 32 | w[(i + 1) % words];
        return std::uint32_t(pair >> (64 - begin % 32 - L)) & (0xffffffffu >> (32 - L));
    }
    std::uint32_t s = 0;
    for (unsigned i = 0; i < L; ++i) {
        const std::size_t x = (begin + i) % bits;
        s = s << 1 | ((w[x / 32] >> (31 - x % 32)) & 1);
    }
    return s;
}

std::uint32_t fine_word(const std::uint32_t* w, std::size_t t, unsigned bits) {
    if (bits == 2) return (w[t / 4] >> (2 * (t % 4))) & 0x03030303u;
    if (bits == 4) return (w[t / 2] >> (4 * (t % 2))) & 0x0f0f0f0fu;
    const auto* g = w + 3 * (t / 8);
    const auto s = t % 8;
    if (s < 6) return (g[s / 2] >> (3 * (s % 2))) & 0x07070707u;
    if (s == 6) return ((g[0] >> 6) & 0x03030303u) | ((g[1] >> 4) & 0x04040404u);
    return ((g[1] >> 7) & 0x01010101u) | ((g[2] >> 5) & 0x06060606u);
}

// Unused low bits in the last word of a short stream.
bool clean_padding(const CodeType& c, const std::uint32_t* w, std::size_t weights) {
    const std::size_t bits = weights / 4 * (c.coarse ? c.coarse : c.kS), words = (bits + 31) / 32;
    const auto pad = unsigned(words * 32 - bits);
    return !(w[words - 1] & ((1u << pad) - 1));
}

class Sha256 {
public:
    void update(const std::uint8_t* p, std::size_t n) {
        total_ += n;
        if (used_) {
            const auto take = std::min(n, buffer_.size() - used_);
            std::copy_n(p, take, buffer_.begin() + std::ptrdiff_t(used_));
            used_ += take;
            p += take;
            n -= take;
            if (used_ < buffer_.size()) return;
            block(buffer_.data());
            used_ = 0;
        }
        for (; n >= 64; p += 64, n -= 64) block(p);
        std::copy_n(p, n, buffer_.begin());
        used_ = n;
    }
    void update(std::string_view s) { update(reinterpret_cast<const std::uint8_t*>(s.data()), s.size()); }
    std::string hex() {
        const std::uint64_t bits = total_ * 8;
        const std::uint8_t one = 0x80, zero = 0;
        update(&one, 1);
        while (used_ != 56) update(&zero, 1);
        std::uint8_t length[8];
        for (int i = 0; i < 8; ++i) length[i] = std::uint8_t(bits >> (56 - 8 * i));
        update(length, 8);
        std::string out;
        for (const auto word : h_)
            for (int s = 28; s >= 0; s -= 4) out += "0123456789abcdef"[(word >> s) & 15];
        return out;
    }

private:
    void block(const std::uint8_t* p) {
        static constexpr std::uint32_t k[64] = {
            0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
            0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
            0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
            0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
            0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
            0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
            0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
            0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
        std::uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = std::uint32_t(p[4*i]) << 24 | std::uint32_t(p[4*i+1]) << 16 | std::uint32_t(p[4*i+2]) << 8 | p[4*i+3];
        for (int i = 16; i < 64; ++i) {
            const auto a = w[i-15], b = w[i-2];
            w[i] = w[i-16] + (std::rotr(a,7) ^ std::rotr(a,18) ^ (a >> 3)) + w[i-7] +
                   (std::rotr(b,17) ^ std::rotr(b,19) ^ (b >> 10));
        }
        auto [a, b, c, d, e, f, g, h] = h_;
        for (int i = 0; i < 64; ++i) {
            const auto t1 = h + (std::rotr(e,6) ^ std::rotr(e,11) ^ std::rotr(e,25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
            const auto t2 = (std::rotr(a,2) ^ std::rotr(a,13) ^ std::rotr(a,22)) + ((a & b) ^ (a & c) ^ (b & c));
            h = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        const std::uint32_t v[]{a, b, c, d, e, f, g, h};
        for (int i = 0; i < 8; ++i) h_[i] += v[i];
    }
    std::array<std::uint32_t, 8> h_{0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    std::array<std::uint8_t, 64> buffer_{};
    std::size_t used_ = 0;
    std::uint64_t total_ = 0;
};

// ---- header fields ----

const json::Object& object(const json::Value* v, const std::string& where) {
    const auto* o = v ? v->get_if<json::Object>() : nullptr;
    check(o, where + " is not an object");
    return *o;
}
const std::string& string(const json::Value* v, const std::string& where) {
    const auto* s = v ? v->get_if<std::string>() : nullptr;
    check(s, where + " is not a string");
    return *s;
}
Bytes integer(const json::Value* v, const std::string& where) {
    if (const auto* n = v ? v->get_if<json::Number>() : nullptr) {
        Bytes out{};
        const auto* end = n->spelling.data() + n->spelling.size();
        const auto [p, ec] = std::from_chars(n->spelling.data(), end, out);
        if (ec == std::errc{} && p == end) return out;
    }
    fail(where + " is not a nonnegative integer");
}
double real(const json::Value* v, const std::string& where) {
    const auto* n = v ? v->get_if<json::Number>() : nullptr;
    if (n && n->spelling.find_first_of(".eE") != std::string::npos) {
        double out{};
        const auto* end = n->spelling.data() + n->spelling.size();
        const auto [p, ec] = std::from_chars(n->spelling.data(), end, out);
        if (ec == std::errc{} && p == end && std::isfinite(out)) return out;
    }
    fail(where + " is not a real number");
}
const std::string& hash(const json::Value* v, const std::string& where) {
    const auto& s = string(v, where);
    check(s.size() == 64 && s.find_first_not_of("0123456789abcdef") == std::string::npos, where + " is not a SHA-256");
    return s;
}

// Text of a member's value within the text of a canonical object that has been parsed before.
std::string_view member_text(std::string_view text, std::string_view key) {
    std::size_t i = 1;
    const auto skip_string = [&] {
        for (++i; i < text.size() && text[i] != '"'; ++i) if (text[i] == '\\') ++i;
        ++i;
    };
    if (!text.starts_with('{')) return {};
    while (i < text.size() && text[i] == '"') {
        const auto name = i + 1;
        skip_string();
        if (i >= text.size() || text[i] != ':') return {};
        const bool match = text.substr(name, i - 1 - name) == key;
        const auto begin = ++i;
        for (int depth = 0; i < text.size();) {
            const char c = text[i];
            if (c == '"') { skip_string(); continue; }
            if (!depth && (c == ',' || c == '}')) break;
            depth += (c == '{' || c == '[') - (c == '}' || c == ']');
            ++i;
        }
        if (i >= text.size()) return {};
        if (match) return text.substr(begin, i - begin);
        ++i;
    }
    return {};
}

Bytes dtype_bytes(std::string_view t) {
    if (t == "BOOL" || t == "U8" || t == "I8" || t == "F8_E4M3" || t == "F8_E5M2") return 1;
    if (t == "U16" || t == "I16" || t == "F16" || t == "BF16") return 2;
    if (t == "U32" || t == "I32" || t == "F32") return 4;
    if (t == "U64" || t == "I64" || t == "F64") return 8;
    return 0;
}

// Words per row of a PackedRow table: full streams of 256 weights, then one for the rest.
Bytes row_words(const CodeType& c, Bytes d) { return d / 256 * c.words() + (d % 256 ? c.words(std::size_t(d % 256)) : 0); }
Bytes sign_bytes(Bytes n) { return 4 * ((n + 31) / 32); }

Tensor record(const std::string& name, const json::Value& value) {
    const auto where = [&](std::string_view field) { return "record " + name + ": " + std::string(field); };
    const auto& fields = object(&value, "record " + name);
    const auto get = [&](std::string_view key) { return json::member(&value, key); };
    Tensor t;
    t.name = name;
    t.role = string(get("role"), where("role"));
    const auto& kind = string(get("kind"), where("kind"));
    std::vector<std::string_view> keys{"kind", "layer", "role", "shape", "parts"};
    const auto also = [&](std::initializer_list<std::string_view> more) { keys.insert(keys.end(), more); };
    std::string_view data = "data", scale;
    if (kind == "packed") {
        t.kind = Kind::Packed; data = "streams"; scale = "s_row";
        also({"code","effort","unit","centre","L","kS","V","rot_in","rot_out","sign_in"});
    } else if (kind == "plain8") {
        t.kind = Kind::Plain8; data = "u8"; scale = "s_row";
        also({"rot_in","rot_out","sign_in"});
    } else if (kind == "int8row") {
        t.kind = Kind::Int8Row; data = "u8"; scale = "scale";
    } else if (kind == "packedrow") {
        t.kind = Kind::PackedRow; data = "streams"; scale = "scale";
        also({"code","effort","unit","centre","L","kS","V"});
    } else if (kind == "exact") {
        t.kind = Kind::Exact;
        also({"dtype"});
    } else if (kind == "signs") {
        t.kind = Kind::Signs; data = "bits";
        also({"n","block"});
    } else fail(where("unknown kind ") + kind);
    // Missing keys are reported by name below.
    for (const auto& field : fields)
        check(std::ranges::find(keys, field.first) != keys.end(), where("unknown key ") + field.first);

    const auto* layer = get("layer");
    const auto* number = layer ? layer->get_if<json::Number>() : nullptr;
    if (!number || number->spelling != "-1") {
        const auto l = integer(layer, where("layer"));
        check(l < 100000, where("layer is out of range"));
        t.layer = int(l);
    }
    const auto* shape = get("shape") ? get("shape")->get_if<json::Array>() : nullptr;
    check(shape && shape->size() <= 8, where("shape is not a short array"));
    for (const auto& d : *shape) t.shape.push_back(integer(&d, where("shape")));

    const auto expect_shape = [&](std::initializer_list<Bytes> steps) {
        check(t.shape.size() == steps.size(), where("wrong rank"));
        auto d = t.shape.begin();
        for (const auto step : steps) {
            check(*d && *d % step == 0 && *d <= (Bytes{1} << 40), where("illegal shape"));
            ++d;
        }
    };
    if (t.kind == Kind::Packed || t.kind == Kind::PackedRow) {
        const auto& code = string(get("code"), where("code"));
        t.code = find_code(code);
        check(t.code, where("unknown code type ") + code);
        (void)string(get("effort"), where("effort"));
        const double unit = real(get("unit"), where("unit"));
        check(unit > 0 && unit <= std::numeric_limits<float>::max() && double(float(unit)) == unit,
              where("unit is not a positive FP32 value"));
        t.unit = float(unit);
        check(real(get("centre"), where("centre")) == t.code->centre256 / 256.0 && integer(get("L"), where("L")) == t.code->L &&
              integer(get("kS"), where("kS")) == t.code->kS && integer(get("V"), where("V")) == 4,
              where("centre, L, kS or V differs from the code type"));
    }
    Bytes data_bytes = 0;
    if (t.matrix()) {
        expect_shape({16, 16});
        const auto block = [&](std::string_view key, Bytes n) {
            const auto b = integer(get(key), where(key));
            check(std::has_single_bit(b) && b <= (1u << 30) && n % b == 0, where(key) + " is no power of two dividing the matrix");
            return unsigned(b);
        };
        t.rot_out = block("rot_out", t.rows());
        t.rot_in = block("rot_in", t.cols());
        const auto* sign = get("sign_in");
        check(sign, where("sign_in is missing"));
        if (!std::holds_alternative<std::nullptr_t>(sign->data)) t.sign_in = string(sign, where("sign_in"));
        check(t.sign_in.empty() == (t.rot_in == 1), where("sign_in does not match rot_in"));
        data_bytes = t.kind == Kind::Plain8 ? mul(t.rows(), t.cols())
                                            : mul(mul(t.rows() / 16, t.cols() / 16), 4 * t.code->words());
    } else if (t.kind == Kind::Int8Row) {
        expect_shape({1, 1});
        data_bytes = mul(t.rows(), t.cols());
    } else if (t.kind == Kind::PackedRow) {
        expect_shape({1, 32});
        data_bytes = mul(t.rows(), 4 * row_words(*t.code, t.cols()));
    } else if (t.kind == Kind::Exact) {
        t.dtype = string(get("dtype"), where("dtype"));
        data_bytes = dtype_bytes(t.dtype);
        check(data_bytes, where("unknown dtype ") + t.dtype);
        for (const auto d : t.shape) data_bytes = mul(data_bytes, d);
        check(data_bytes, where("empty tensor"));
    } else {
        expect_shape({1});
        const auto n = integer(get("n"), where("n")), b = integer(get("block"), where("block"));
        check(n == t.rows() && std::has_single_bit(b) && b <= (1u << 30) && n % b == 0, where("n or block is illegal"));
        t.rot_in = unsigned(b);
        data_bytes = sign_bytes(n);
    }

    const auto* parts = get("parts");
    for (const auto& field : object(parts, where("parts"))) {
        const auto& key = field.first;
        const auto* pair = field.second.get_if<json::Array>();
        check(pair && pair->size() == 2, where("part ") + key + " is not [offset, bytes]");
        const Part part{integer(&(*pair)[0], where("part ") + key), integer(&(*pair)[1], where("part ") + key)};
        Bytes expected = 0;
        if (key == data) { expected = data_bytes; t.data = part; }
        else if (!scale.empty() && key == scale) { expected = mul(2, t.rows()); t.scale = part; }
        else if (t.matrix() && t.rot_out > 1 && key == "out_signs") { expected = sign_bytes(t.rows()); t.out_signs = part; }
        else fail(where("unexpected part ") + key);
        check(part.bytes == expected, where("part ") + key + " has " + std::to_string(part.bytes) + " bytes, expected " +
              std::to_string(expected));
    }
    check(t.data && (scale.empty() || t.scale) && (!t.matrix() || (t.rot_out > 1) == bool(t.out_signs)),
          where("a part is missing"));
    return t;
}

template<class T> T load(const std::vector<std::uint8_t>& bytes, std::size_t index) {
    T v;
    std::memcpy(&v, bytes.data() + index * sizeof v, sizeof v);
    return v;
}

template<class T> void fwht(std::span<T> x, std::size_t block) {
    if (!std::has_single_bit(block) || x.size() % block)
        throw std::invalid_argument("FWHT block must be a power of two dividing the size");
    if (block == 1) return;
    const T norm = T(1) / std::sqrt(T(block));
    for (std::size_t start = 0; start < x.size(); start += block) {
        T* v = x.data() + start;
        for (std::size_t gap = 1; gap < block; gap *= 2)
            for (std::size_t i = 0; i < block; i += 2 * gap)
                for (std::size_t j = i; j < i + gap; ++j) {
                    const T a = v[j], b = v[j + gap];
                    v[j] = a + b;
                    v[j + gap] = a - b;
                }
        for (std::size_t i = 0; i < block; ++i) v[i] *= norm;
    }
}

void expect_size(std::size_t got, std::size_t want) {
    if (got != want) throw std::invalid_argument("FITQ: vector size does not match the matrix");
}
} // namespace

std::span<const CodeType> code_types() { return kCodes; }
const CodeType* find_code(std::string_view name) {
    for (const auto& c : kCodes) if (c.name == name) return &c;
    return nullptr;
}
std::string_view kind_name(Kind k) {
    constexpr std::string_view names[]{"packed", "plain8", "int8row", "packedrow", "exact", "signs"};
    return names[unsigned(k)];
}

void decode_ring(const CodeType& c, const std::uint32_t* w, std::size_t weights, std::uint8_t* q) {
    static constexpr std::uint32_t K[4]{0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
    static constexpr std::uint32_t K0[4]{0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u};
    static constexpr std::uint32_t K1[4]{0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
    if (!weights || weights % 32) throw std::invalid_argument("FITQ stream needs a multiple of 32 weights");
    const std::size_t steps = weights / 4, step = c.coarse ? c.coarse : c.kS, bits = steps * step;
    const auto* fine = w + (bits + 31) / 32;
    for (std::size_t t = 0; t < steps; ++t) {
        const auto x = window(w, bits, (t + 1) * step, c.L);
        std::uint32_t r;
        if (!c.coarse) {
            r = x * K[t % 4];
            r += (r & 0x87878787u) * 0x11u;
        } else {
            const auto a = x * K0[t % 4];
            r = (a & 0x0f0f0f0fu) + ((a >> 4) & 0x0f0f0f0fu);
            if (c.two_products) r += (x * K1[t % 4]) & 0x0f0f0f0fu;
            r = c.coarse_scale * r + c.fine_scale * fine_word(fine, t, c.fine);
        }
        std::memcpy(q + 4 * t, &r, 4);
    }
}

std::filesystem::path resolve(const std::filesystem::path& path) {
    std::error_code ec;
    if (!std::filesystem::is_directory(path, ec)) return path;
    std::filesystem::path found;
    for (const auto& entry : std::filesystem::directory_iterator(path)) {
        if (entry.path().extension() != ".fitq" || !entry.is_regular_file()) continue;
        check(found.empty(), "the folder holds more than one *.fitq file, name one of them");
        found = entry.path();
    }
    check(!found.empty(), "the folder holds no *.fitq file");
    return found;
}

bool is_fitq(const std::filesystem::path& path) {
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec)) {
        for (const auto& entry : std::filesystem::directory_iterator(path, ec))
            if (entry.path().extension() == ".fitq") return true;
        return false;
    }
    std::ifstream f(path, std::ios::binary);
    char magic[4]{};
    return f.read(magic, 4) && std::string_view(magic, 4) == "FITQ";
}

std::string sha256(std::span<const std::uint8_t> bytes) {
    Sha256 h;
    h.update(bytes.data(), bytes.size());
    return h.hex();
}

File File::open(const std::filesystem::path& requested) {
    File out;
    out.path_ = resolve(requested);
    std::ifstream f(out.path_, std::ios::binary);
    check(f.good(), "cannot open the file");
    out.size_ = std::filesystem::file_size(out.path_);
    std::uint8_t head[16];
    check(out.size_ >= sizeof head && f.read(reinterpret_cast<char*>(head), sizeof head), "the file is too short");
    std::uint32_t version;
    std::uint64_t length;
    std::memcpy(&version, head + 4, 4);
    std::memcpy(&length, head + 8, 8);
    check(!std::memcmp(head, "FITQ", 4), "bad magic");
    check(version == 1, "container version " + std::to_string(version) + " is not supported, this reader takes 1.x files");
    check(length && length <= kMaxHeader && length <= out.size_ - 16 && (16 + length) % kAlign == 0, "bad header length");
    std::string text(std::size_t(length), '\0');
    check(bool(f.read(text.data(), std::streamsize(length))), "short header");
    out.payload_ = 16 + length;
    const auto last = text.find_last_not_of(' ');
    check(last != std::string::npos && text.size() - (last + 1) < kAlign, "the header padding is not minimal");
    text.resize(last + 1);
    json::Value root;
    try {
        root = json::parse(text);
    } catch (const std::invalid_argument& e) {
        fail(std::string("header: ") + e.what());
    }
    const auto& top = object(&root, "header");
    check(top.size() == 4 && top.contains("format") && top.contains("meta") && top.contains("tensors") && top.contains("version"),
          "the header needs exactly format, meta, tensors and version");
    check(string(&top.at("format"), "format") == "FITQ" && integer(&top.at("version"), "version") == 1, "bad format or version");
    out.meta_ = top.at("meta");
    const auto* meta = &out.meta_;
    (void)object(meta, "meta");

    // The signature covers the stored header text with its own digits set to 0.
    const auto& signature = hash(json::member(meta, "signature"), "meta.signature");
    constexpr std::string_view marker = "\"signature\":\"";
    const auto at = text.find(marker);
    check(at != std::string::npos && text.find(marker, at + 1) == std::string::npos &&
          text.compare(at + marker.size(), 64, signature) == 0, "meta.signature has to occur once");
    auto blank = text;
    blank.replace(at + marker.size(), 64, 64, '0');
    Sha256 header_hash;
    header_hash.update(blank);
    check(header_hash.hex() == signature, "meta.signature does not match the header");
    const auto hash_text = member_text(member_text(text, "meta"), "tensor_sha256"), tensor_text = member_text(text, "tensors");
    check(!hash_text.empty() && !tensor_text.empty(), "the header is not canonical JSON");
    out.weights_ = hash(json::member(meta, "weights_sha256"), "meta.weights_sha256");
    Sha256 weights;
    for (const std::string_view s : {std::string_view("{\"tensor_sha256\":"), hash_text, std::string_view(",\"tensors\":"),
                                     tensor_text, std::string_view("}")}) weights.update(s);
    check(weights.hex() == out.weights_, "meta.weights_sha256 does not match the header");
    check(!json::member(meta, "sizes") && !json::member(meta, "stats"), "meta.sizes and meta.stats are not part of 1.x headers");
    const auto* names = json::member(meta, "names");
    check(object(names, "meta.names").size() == 4, "meta.names needs exactly embedding, experts, head and layers");
    for (const auto* key : {"embedding", "experts", "head", "layers"})
        check(!string(json::member(names, key), std::string("meta.names.") + key).empty(), std::string("meta.names.") + key + " is empty");

    const auto& records = object(&top.at("tensors"), "tensors");
    check(!records.empty(), "no tensors");
    for (const auto& item : records) out.tensors_.push_back(record(item.first, item.second));
    std::ranges::sort(out.tensors_, {}, &Tensor::name);
    for (const auto& item : object(json::member(meta, "tensor_sha256"), "meta.tensor_sha256"))
        out.hashes_.emplace(item.first, hash(&item.second, "meta.tensor_sha256 of " + item.first));
    check(out.hashes_.size() == out.tensors_.size(), "meta.tensor_sha256 does not list the tensors");

    // The parts follow each other by tensor and part name, 64-byte aligned, up to the end of the file.
    const Bytes payload_bytes = out.size_ - out.payload_;
    Bytes end = 0;
    for (auto& t : out.tensors_) {
        check(out.hashes_.contains(t.name), "meta.tensor_sha256 lacks " + t.name);
        // By name: out_signs < s_row < streams < u8 and scale < streams < u8.
        for (auto* part : {&t.out_signs, &t.scale, &t.data}) {
            if (!*part) continue;
            check(part->offset == align_up(end), "record " + t.name + ": a part is misaligned, overlaps or leaves a gap");
            check(part->offset <= payload_bytes && part->bytes <= payload_bytes - part->offset,
                  "record " + t.name + ": a part ends outside the file");
            const auto before = end;
            end = part->offset + part->bytes;
            part->offset += out.payload_;
            out.previous_end_[part->offset] = before + out.payload_;
        }
    }
    check(end == payload_bytes, "the file does not end at the last part");
    for (const auto& t : out.tensors_) {
        if (t.sign_in.empty()) continue;
        const auto* signs = out.find(t.sign_in);
        check(signs && signs->kind == Kind::Signs && signs->rows() == t.cols() && signs->rot_in == t.rot_in,
              "record " + t.name + ": sign_in does not fit");
    }
    return out;
}

const Tensor* File::find(std::string_view name) const {
    const auto it = std::ranges::lower_bound(tensors_, name, {}, [](const Tensor& t) { return std::string_view(t.name); });
    return it != tensors_.end() && it->name == name ? &*it : nullptr;
}
const Tensor& File::at(std::string_view name) const {
    const auto* t = find(name);
    check(t, "missing tensor " + std::string(name));
    return *t;
}
const std::string& File::name_of(std::string_view key) const {
    return string(json::member(json::member(&meta_, "names"), key), "meta.names." + std::string(key));
}

std::vector<std::uint8_t> File::read(const Part& p) const { return read(p, 0, p.bytes); }
std::vector<std::uint8_t> File::read(const Part& p, Bytes offset, Bytes bytes) const {
    check(offset <= p.bytes && bytes <= p.bytes - offset, "read outside a part");
    std::vector<std::uint8_t> out(static_cast<std::size_t>(bytes));
    std::ifstream f(path_, std::ios::binary);
    f.seekg(static_cast<std::streamoff>(p.offset + offset));
    check(f.good() && f.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(bytes)), "short read");
    return out;
}

void File::verify(const Tensor& t) const {
    const auto where = "record " + t.name + ": ";
    std::ifstream f(path_, std::ios::binary);
    check(f.good(), "cannot open the file");
    Sha256 digest;
    std::vector<std::uint8_t> chunk(4 * MiB);
    const auto read_chunk = [&](Bytes n) {
        check(bool(f.read(reinterpret_cast<char*>(chunk.data()), static_cast<std::streamsize>(n))), where + "short read");
        return std::span<const std::uint8_t>(chunk.data(), static_cast<std::size_t>(n));
    };
    const auto check_signs = [&](const Part& p, Bytes n) {
        check(!(n % 32) || !(load<std::uint32_t>(read(p), std::size_t(n / 32)) >> (n % 32)), where + "unused sign bits are set");
    };
    for (const auto* p : {&t.out_signs, &t.scale, &t.data}) {
        if (!*p) continue;
        const auto gap = previous_end_.at(p->offset);
        f.seekg(static_cast<std::streamoff>(gap));
        check(std::ranges::all_of(read_chunk(p->offset - gap), [](auto b) { return !b; }), where + "nonzero bytes before a part");
        for (Bytes done = 0; done < p->bytes;) {
            const auto bytes = read_chunk(std::min<Bytes>(chunk.size(), p->bytes - done));
            digest.update(bytes.data(), bytes.size());
            check(t.dtype != "BOOL" || std::ranges::all_of(bytes, [](auto b) { return b <= 1; }), where + "a BOOL is not 0 or 1");
            done += bytes.size();
        }
    }
    check(digest.hex() == hashes_.find(t.name)->second, where + "the payload does not match its SHA-256");
    if (t.scale) {
        const auto scales = read(t.scale);
        for (std::size_t r = 0; r < t.rows(); ++r) {
            const auto h = load<std::uint16_t>(scales, r);
            check((h & 0x7fff) && (h & 0x7c00) != 0x7c00, where + "a row scale is zero or not finite");
        }
    }
    if (t.kind == Kind::Signs) check_signs(t.data, t.rows());
    if (t.out_signs) check_signs(t.out_signs, t.rows());
    if (const auto tail = t.kind == Kind::PackedRow ? std::size_t(t.cols() % 256) : 0) {
        const auto stride = 4 * row_words(*t.code, t.cols());
        std::vector<std::uint32_t> words(t.code->words(tail));
        for (Bytes r = 0; r < t.rows(); ++r) {
            const auto bytes = read(t.data, (r + 1) * stride - 4 * words.size(), 4 * words.size());
            std::memcpy(words.data(), bytes.data(), bytes.size());
            check(clean_padding(*t.code, words.data(), tail), where + "unused stream bits are set");
        }
    }
}

std::string File::sidecar(const std::string& name) const {
    const auto* entry = json::member(json::member(&meta_, "source_files"), name);
    if (!entry) return {};
    const auto size = integer(json::member(entry, "bytes"), "size of " + name);
    const auto& expected = hash(json::member(entry, "sha256"), "SHA-256 of " + name);
    const auto file = path_.parent_path() / name;
    std::error_code ec;
    check(std::filesystem::is_regular_file(file, ec), name + " is missing beside the checkpoint");
    check(size <= 1024 * MiB && std::filesystem::file_size(file) == size, name + " does not have the size the checkpoint lists");
    std::string text(static_cast<std::size_t>(size), '\0');
    std::ifstream f(file, std::ios::binary);
    check(f.good() && f.read(text.data(), static_cast<std::streamsize>(size)), "cannot read " + name);
    check(sha256({reinterpret_cast<const std::uint8_t*>(text.data()), text.size()}) == expected,
          name + " does not match the SHA-256 the checkpoint lists");
    return text;
}

float bf16_to_fp32(std::uint16_t h) { return std::bit_cast<float>(std::uint32_t(h) << 16); }
float fp16_to_fp32(std::uint16_t h) {
    const std::uint32_t sign = std::uint32_t(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
    if (e == 31) return std::bit_cast<float>(sign | 0x7f800000u | m << 13);
    if (e) return std::bit_cast<float>(sign | (e + 112) << 23 | m << 13);
    const float value = float(m) * 0x1p-24f;
    return sign ? -value : value;
}

void fwht_inplace(std::span<float> x, std::size_t block) { fwht(x, block); }
void fwht_inplace(std::span<double> x, std::size_t block) { fwht(x, block); }

Matrix load_rows(const File& f, std::string_view name, Bytes first, Bytes count) {
    const auto& t = f.at(name);
    check(t.kind != Kind::Signs && t.shape.size() <= 2, t.name + " is not a matrix or table");
    check(count && first <= t.rows() && count <= t.rows() - first, "rows outside " + t.name);
    check(t.kind != Kind::Packed || (first % 16 == 0 && count % 16 == 0), "packed rows come in tiles of 16");
    Matrix m;
    m.info = t;
    const auto stride = t.data.bytes / t.rows();
    m.data = f.read(t.data, first * stride, count * stride);
    if (t.scale) m.scale = f.read(t.scale, 2 * first, 2 * count);
    if (!t.sign_in.empty()) m.in_signs = f.read(f.at(t.sign_in).data);
    if (t.out_signs && count == t.rows()) m.out_signs = f.read(t.out_signs);
    if (!m.info.shape.empty()) m.info.shape.front() = count;
    return m;
}
Matrix load_matrix(const File& f, std::string_view name) { return load_rows(f, name, 0, f.at(name).rows()); }

void fitq_codes_row(const Matrix& m, std::size_t row, std::span<std::uint8_t> q) {
    const auto K = m.cols();
    expect_size(q.size(), K);
    if (row >= m.rows()) throw std::out_of_range("FITQ row");
    const auto& t = m.info;
    if (t.kind == Kind::Plain8 || t.kind == Kind::Int8Row) {
        std::memcpy(q.data(), m.data.data() + row * K, K);
        return;
    }
    if (!t.code) throw std::invalid_argument("FITQ: this tensor has no codes");
    std::uint32_t words[48];
    std::uint8_t ring[256];
    const auto decode = [&](std::size_t word, std::size_t weights) {
        std::memcpy(words, m.data.data() + 4 * word, 4 * t.code->words(weights));
        decode_ring(*t.code, words, weights, ring);
    };
    const auto W = t.code->words();
    if (t.kind == Kind::Packed) {
        for (std::size_t j = 0; j < K / 16; ++j) {
            decode((row / 16 * (K / 16) + j) * W, 256);
            std::memcpy(q.data() + 16 * j, ring + 16 * (row % 16), 16);
        }
        return;
    }
    std::size_t word = row * std::size_t(row_words(*t.code, K));
    for (std::size_t begin = 0; begin < K; begin += 256, word += W) {
        const auto n = std::min<std::size_t>(256, K - begin);
        decode(word, n);
        std::memcpy(q.data() + begin, ring, n);
    }
}

void fitq_dequant_row(const Matrix& m, std::size_t row, std::span<float> out) {
    const auto& t = m.info;
    const auto K = m.cols();
    expect_size(out.size(), K);
    if (row >= m.rows()) throw std::out_of_range("FITQ row");
    if (t.kind == Kind::Exact) {
        for (std::size_t i = 0; i < K; ++i) {
            const auto at = row * K + i;
            if (t.dtype == "BF16") out[i] = bf16_to_fp32(load<std::uint16_t>(m.data, at));
            else if (t.dtype == "F16") out[i] = fp16_to_fp32(load<std::uint16_t>(m.data, at));
            else if (t.dtype == "F32") out[i] = load<float>(m.data, at);
            else throw std::invalid_argument("FITQ: no FP32 view of " + t.dtype);
        }
        return;
    }
    std::vector<std::uint8_t> q(K);
    fitq_codes_row(m, row, q);
    const float scale = fp16_to_fp32(load<std::uint16_t>(m.scale, row));
    const float centre = t.code ? t.code->centre() : 128.0f, unit = t.code ? t.unit : 1.0f;
    // Left to right in FP32: FORMAT.md 6.7.
    for (std::size_t i = 0; i < K; ++i) out[i] = (float(q[i]) - centre) * unit * scale;
}

void original_row(const Matrix& m, std::size_t row, std::span<float> out) {
    if (!m.info.matrix()) return fitq_dequant_row(m, row, out);
    const auto K = m.cols(), block = std::size_t(m.info.rot_out);
    expect_size(out.size(), K);
    if (row >= m.rows()) throw std::out_of_range("FITQ row");
    if (block > 1 && m.out_signs.empty()) throw std::invalid_argument("FITQ: the output rotation needs the whole matrix");
    // Row and column i, j of a Hadamard block have the sign (-1)^popcount(i & j).
    std::vector<double> sum(K);
    std::vector<float> rotated(K);
    const auto first = row / block * block;
    for (std::size_t i = 0; i < block; ++i) {
        fitq_dequant_row(m, first + i, rotated);
        const double s = std::popcount(i & (row - first)) & 1 ? -1 : 1;
        for (std::size_t k = 0; k < K; ++k) sum[k] += s * rotated[k];
    }
    fwht_inplace(std::span<double>(sum), m.info.rot_in);
    const double norm = (block > 1 ? sign_at(m.out_signs.data(), row) : 1.0f) / std::sqrt(double(block));
    for (std::size_t k = 0; k < K; ++k)
        out[k] = float(sum[k] * norm * (m.info.rot_in > 1 ? sign_at(m.in_signs.data(), k) : 1.0f));
}

std::vector<float> rotate_input(const Matrix& m, std::span<const float> x) {
    expect_size(x.size(), m.cols());
    std::vector<float> out(x.begin(), x.end());
    if (m.info.rot_in == 1) return out;
    for (std::size_t i = 0; i < out.size(); ++i) out[i] *= sign_at(m.in_signs.data(), i);
    fwht_inplace(std::span<float>(out), m.info.rot_in);
    return out;
}

Activation quantize_activation(std::span<const float> x) {
    Activation a;
    float peak = 1e-8f;
    for (const float v : x) peak = std::max(peak, std::fabs(v));
    const float inverse = 127.0f / peak;
    a.scale = peak / 127.0f;
    a.codes.reserve(x.size());
    for (const float v : x) {
        const auto q = std::int32_t(std::clamp(std::nearbyint(v * inverse), -127.0f, 127.0f)); // Ties to even.
        a.codes.push_back(std::int8_t(q));
        a.sum += q;
    }
    return a;
}

std::vector<float> linear_a8_rotated(const Matrix& m, const Activation& a, std::vector<std::int32_t>* dots) {
    if (!m.info.matrix()) throw std::invalid_argument("FITQ: not a matrix");
    expect_size(a.codes.size(), m.cols());
    const float centre = m.info.code ? m.info.code->centre() : 128.0f, unit = m.info.code ? m.info.unit : 1.0f;
    std::vector<std::uint8_t> q(m.cols());
    std::vector<float> y(m.rows());
    if (dots) dots->assign(m.rows(), 0);
    for (std::size_t r = 0; r < y.size(); ++r) {
        fitq_codes_row(m, r, q);
        std::int32_t dot = 0;
        for (std::size_t k = 0; k < q.size(); ++k) dot += std::int32_t(q[k]) * a.codes[k];
        if (dots) (*dots)[r] = dot;
        // Same order of operations as fit_result in backends/gemma4/fitq.inc.
        y[r] = (float(dot) - float(a.sum) * centre) * (a.scale * unit * fp16_to_fp32(load<std::uint16_t>(m.scale, r)));
    }
    return y;
}

void unrotate_output(const Matrix& m, std::span<float> y) {
    expect_size(y.size(), m.rows());
    if (m.info.rot_out == 1) return;
    if (m.out_signs.empty()) throw std::invalid_argument("FITQ: the output rotation needs the whole matrix");
    fwht_inplace(y, m.info.rot_out);
    for (std::size_t i = 0; i < y.size(); ++i) y[i] *= sign_at(m.out_signs.data(), i);
}

std::vector<float> linear_a8(const Matrix& m, std::span<const float> x) {
    auto y = linear_a8_rotated(m, quantize_activation(rotate_input(m, x)));
    unrotate_output(m, y);
    return y;
}

std::vector<float> linear_fp32(const Matrix& m, std::span<const float> x) {
    if (!m.info.matrix()) throw std::invalid_argument("FITQ: not a matrix");
    const auto rotated = rotate_input(m, x);
    std::vector<float> row(m.cols()), y(m.rows());
    for (std::size_t r = 0; r < y.size(); ++r) {
        fitq_dequant_row(m, r, row);
        double sum = 0;
        for (std::size_t k = 0; k < row.size(); ++k) sum += double(row[k]) * rotated[k];
        y[r] = float(sum);
    }
    unrotate_output(m, y);
    return y;
}
} // namespace rdna4::fitq
