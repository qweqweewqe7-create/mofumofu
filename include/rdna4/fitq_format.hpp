#pragma once
// FITQ 1.0 container (*.fitq) reader and CPU reference math. No GPU headers.
//
// Follows FORMAT.md v1.0.5 of github.com/Morrowmake/fitq (container version 1). The code types, their constants and the
// decode rules come from its normative reference decoder (Copyright 2026 Morrowmake, Apache-2.0, licenses/apache-2.0.txt).
//
// A matrix [N, K] is stored in the rotated basis: W = So Ho W~ Hi Si, with sign diagonals S and block Hadamard matrices H.
// The integer stages (stream decode, sign bits, dot products of given A8 codes) are exact, so a GPU kernel has to reproduce
// them bit for bit. The float stages (rotation, scaling) are FP32 in the butterfly order of the GPU kernels and agree up to
// rounding: the kernels use a reciprocal square root and fast math.
#include <rdna4/hardware.hpp>
#include <rdna4/json.hpp>
#include <cstdint>
#include <filesystem>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace rdna4::fitq {

// t2, t2p5, t3: one circular bit stream of kS bits per step. t3p5, t4, t5, t6: a circular coarse stream of `coarse` bits
// per step, then planar words with `fine` bits per weight. Every step gives four weights.
struct CodeType {
    std::string_view name;
    unsigned L, kS, coarse, fine;  // coarse == 0: a single stream
    bool two_products;             // Coarse value from two multiplications (t4, t5, t6) or one (t3p5).
    std::uint32_t coarse_scale, fine_scale;
    unsigned centre256;            // centre * 256
    float centre() const { return float(centre256) / 256.0f; }
    // u32 words of a stream with this many weights, a multiple of 32. A 16 x 16 tile has 256.
    std::size_t words(std::size_t weights = 256) const { return (weights / 4 * kS + 31) / 32; }
};
std::span<const CodeType> code_types();
const CodeType* find_code(std::string_view name); // Null when unknown.

// Weights of one stream as unsigned codes. A tile holds its 16 x 16 weights row by row.
void decode_ring(const CodeType&, const std::uint32_t* words, std::size_t weights, std::uint8_t* codes);

enum class Kind : std::uint8_t { Packed, Plain8, Int8Row, PackedRow, Exact, Signs };
std::string_view kind_name(Kind);

struct Part {
    Bytes offset{}, bytes{}; // The offset counts from the start of the file.
    explicit operator bool() const { return bytes != 0; }
};

struct Tensor {
    std::string name, role;
    Kind kind{};
    int layer{-1};
    std::vector<Bytes> shape;        // Slowest dimension first: [outputs, inputs] of a matrix.
    const CodeType* code{};          // Packed, PackedRow
    float unit{};                    // Packed, PackedRow
    unsigned rot_in{1}, rot_out{1};  // Hadamard blocks, 1: no rotation. Signs keep their block in rot_in.
    std::string sign_in;             // Name of the input Signs record, empty without a rotation.
    std::string dtype;               // Exact
    Part data;                       // streams, u8, data or bits, by kind
    Part scale;                      // FP16 per row: s_row or scale
    Part out_signs;
    Bytes rows() const { return shape.empty() ? 1 : shape.front(); }
    Bytes cols() const { return shape.size() < 2 ? 1 : shape[1]; }
    Bytes bytes() const { return data.bytes + scale.bytes + out_signs.bytes; }
    bool matrix() const { return kind == Kind::Packed || kind == Kind::Plain8; }
};

// The file for a path that names a *.fitq file or a folder with exactly one. Throws std::runtime_error.
std::filesystem::path resolve(const std::filesystem::path&);
// True for a file that starts with the FITQ magic and for a folder with *.fitq files.
bool is_fitq(const std::filesystem::path&);

std::string sha256(std::span<const std::uint8_t>); // Lowercase hex.

class File {
public:
    // Reads the header and checks the container, header signature, weight identity, every record and the layout of every
    // part against the file size. The payload is not read. Throws std::runtime_error naming the field or record.
    static File open(const std::filesystem::path&);

    const std::filesystem::path& path() const { return path_; }
    Bytes size() const { return size_; }
    Bytes payload_offset() const { return payload_; }
    const std::vector<Tensor>& tensors() const { return tensors_; } // Sorted by name.
    const Tensor* find(std::string_view name) const;
    const Tensor& at(std::string_view name) const;
    const json::Value& meta() const { return meta_; }
    const std::string& weights_sha256() const { return weights_; }
    // One of meta.names: layers, experts, embedding or head.
    const std::string& name_of(std::string_view key) const;

    std::vector<std::uint8_t> read(const Part&) const;
    std::vector<std::uint8_t> read(const Part&, Bytes offset, Bytes bytes) const;
    // Reads the whole tensor: hash, zero gap before each part, scales, sign and stream padding.
    void verify(const Tensor&) const;
    // A file the header lists beside this one (tokenizer.json, ...), read and compared with its size and hash.
    // Empty when the header does not list it. Throws when it is listed but missing or different.
    std::string sidecar(const std::string& name) const;

private:
    std::filesystem::path path_;
    Bytes size_{}, payload_{};
    std::vector<Tensor> tensors_;
    std::map<std::string, std::string, std::less<>> hashes_;
    std::map<Bytes, Bytes> previous_end_; // Part offset -> end of the part before it.
    json::Value meta_;
    std::string weights_;
};

float fp16_to_fp32(std::uint16_t);
float bf16_to_fp32(std::uint16_t);
// Bit i set: coordinate i is negated.
inline float sign_at(const std::uint8_t* bits, std::size_t i) { return (bits[i >> 3] >> (i & 7)) & 1 ? -1.0f : 1.0f; }

// Orthonormal Walsh-Hadamard transform (Sylvester order) of each consecutive block. block is a power of two dividing the
// size. Applying it twice gives the input back.
void fwht_inplace(std::span<float> values, std::size_t block);
void fwht_inplace(std::span<double> values, std::size_t block);

// A table or matrix in host memory, exactly as stored.
struct Matrix {
    Tensor info;
    std::vector<std::uint8_t> data, scale, in_signs, out_signs;
    std::size_t rows() const { return std::size_t(info.rows()); }
    std::size_t cols() const { return std::size_t(info.cols()); }
};
Matrix load_matrix(const File&, std::string_view name);
// Rows [first, first + count) without the rest of the file, in steps of 16 for Packed. The output signs come along only
// for whole matrices.
Matrix load_rows(const File&, std::string_view name, Bytes first, Bytes count);

// Unsigned codes q of a row. Not for Exact.
void fitq_codes_row(const Matrix&, std::size_t row, std::span<std::uint8_t> codes);
// FP32 values of a stored row: the rotated basis for Packed and Plain8, the table row itself for Int8Row, PackedRow and
// Exact BF16, F16 and F32.
void fitq_dequant_row(const Matrix&, std::size_t row, std::span<float> values);
// Row of the original matrix, both rotations undone in FP64 (FORMAT.md 7.4).
void original_row(const Matrix&, std::size_t row, std::span<float> values);

// Rotated input quantized to int8 with one scale: x~ = codes * scale.
struct Activation {
    std::vector<std::int8_t> codes;
    float scale{};    // peak / 127
    std::int32_t sum{};
};
std::vector<float> rotate_input(const Matrix&, std::span<const float> x);
Activation quantize_activation(std::span<const float> rotated);
// y~ before the output rotation. dots receives the raw integer products when given.
std::vector<float> linear_a8_rotated(const Matrix&, const Activation&, std::vector<std::int32_t>* dots = nullptr);
void unrotate_output(const Matrix&, std::span<float> y);
// y = W x. A8 is what the int8 kernels compute. Fp32 keeps the rotated input in FP32, the reference where rot_in is 1.
std::vector<float> linear_a8(const Matrix&, std::span<const float> x);
std::vector<float> linear_fp32(const Matrix&, std::span<const float> x);

} // namespace rdna4::fitq
