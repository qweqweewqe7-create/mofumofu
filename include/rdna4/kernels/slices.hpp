// Rows of GGUF weight blocks as int8 slices, for quantized matrix kernels on RDNA4.
//
// A slice is 64 weights. Each format describes it as a few parts: weights with one scale that meet one activation
// block. The block carries its own sum (g4::block_q8_1::s), so a format's offset costs one multiply-add a part
// instead of a second dot product.
#pragma once
#include "iq_tables.hpp"

#include <hip/hip_runtime.h>
#include <cstdint>

namespace rdna4::kernels::slices {

inline constexpr int kSlice = 64;

template <int N>
__device__ __forceinline__ void fetch(const uint8_t* from, uint32_t (&to)[N]) {
    __builtin_memcpy(to, reinterpret_cast<const uint16_t*>(from), sizeof(to)); // GGUF blocks are 2-byte aligned.
}
__device__ __forceinline__ float half_at(const uint8_t* p) {
    return __half2float(*reinterpret_cast<const __half*>(p));
}
__device__ __forceinline__ uint32_t bits(uint32_t v, int first, int count) { return __builtin_amdgcn_ubfe(v, first, count); }
constexpr uint32_t each_byte(uint32_t v) { return v * 0x01010101u; }

template <int Parts>
struct Slice {
    static constexpr int kWords = kSlice / 4 / Parts;
    uint32_t q[Parts][kWords]; // Four int8 weights a word.
    float scale[Parts], offset[Parts]; // weight = scale * q + offset
};

// Two parts of 32 weights, one activation block each.
struct Halves {
    static constexpr int kParts = 2;
    static constexpr bool kOffset = false;
    __device__ static int block(int slice, int part) { return slice * 2 + part; }
    __device__ static int word(int, int) { return 0; }
};

// Two blocks of an FP16 scale and 4 N bytes. Together they are 4-byte aligned, so one load of whole words gets both:
// the halves of a word that straddle the first block are put back together afterwards.
template <int N>
__device__ __forceinline__ void block_pair(const uint8_t* row, int slice, float (&d)[2], uint32_t (&data)[2][N]) {
    constexpr int kWords = 2 * N + 1;
    struct Pair { uint32_t w[kWords]; } pair;
    __builtin_memcpy(&pair, reinterpret_cast<const uint32_t*>(row) + size_t(slice) * kWords, sizeof(pair));
    for (int i = 0; i < N; ++i) {
        data[0][i] = __builtin_amdgcn_alignbit(pair.w[i + 1], pair.w[i], 16);
        data[1][i] = pair.w[N + 1 + i];
    }
    d[0] = __half2float(__builtin_bit_cast(__half, uint16_t(pair.w[0])));
    d[1] = __half2float(__builtin_bit_cast(__half, uint16_t(pair.w[N] >> 16)));
}

// 16 bytes a block: the low nibbles are weights 0-15 and the high ones 16-31, both + 8.
struct Q4_0 : Halves {
    static constexpr bool kOffset = true;
    __device__ static void read(const uint8_t* row, int slice, Slice<2>& s) {
        uint32_t v[2][4];
        block_pair(row, slice, s.scale, v);
        for (int p = 0; p < 2; ++p) {
            for (int i = 0; i < 4; ++i) {
                s.q[p][i] = v[p][i] & each_byte(15);
                s.q[p][i + 4] = v[p][i] >> 4 & each_byte(15);
            }
            s.offset[p] = -8.0f * s.scale[p];
        }
    }
};

// 32 int8 a block.
struct Q8_0 : Halves {
    __device__ static void read(const uint8_t* row, int slice, Slice<2>& s) { block_pair(row, slice, s.scale, s.q); }
};

// Q4_K / Q5_K superblock of 256: FP16 scale and minimum scale, eight 6-bit scales and minimums in 12 bytes, (Q5_K: 32
// bytes with the fifth bits,) 128 bytes with the nibbles. Slice j owns 32 of those: low nibbles, then high nibbles.
template <bool Fifth>
struct K45 : Halves {
    static constexpr bool kOffset = true;
    __device__ static void read(const uint8_t* row, int slice, Slice<2>& s) {
        const int j = slice & 3;
        const auto* b = row + size_t(slice >> 2) * (Fifth ? 176 : 144);
        uint32_t v[8], top[8];
        fetch(b + (Fifth ? 48 : 16) + 32 * j, v);
        if constexpr (Fifth) fetch(b + 16, top);
        for (int i = 0; i < 8; ++i) {
            s.q[0][i] = v[i] & each_byte(15);
            s.q[1][i] = v[i] >> 4 & each_byte(15);
            if constexpr (Fifth) {
                s.q[0][i] |= (top[i] >> 2 * j & each_byte(1)) << 4;
                s.q[1][i] |= (top[i] >> (2 * j + 1) & each_byte(1)) << 4;
            }
        }
        // Word 0 has scales 0-3 and word 1 minimums 0-3 in six bits a byte. Their spare top bits belong to entries
        // 4-7, whose low four bits are in word 2: scale in the low nibble, minimum in the high one.
        uint32_t w[3];
        fetch(b + 4, w);
        const float d = half_at(b), dmin = half_at(b + 2);
        for (int p = 0; p < 2; ++p) {
            const int at = 8 * ((j & 1) * 2 + p);
            const uint32_t scale = j < 2 ? bits(w[0], at, 6) : bits(w[2], at, 4) | bits(w[0], at + 6, 2) << 4;
            const uint32_t least = j < 2 ? bits(w[1], at, 6) : bits(w[2], at + 4, 4) | bits(w[1], at + 6, 2) << 4;
            s.scale[p] = d * float(scale);
            s.offset[p] = -dmin * float(least);
        }
    }
};

// Superblock of 256: 128 bytes with the low four bits, 64 with the high two, 16 int8 scales, FP16 scale. In a half of
// 128 weights, byte c of the first or second 32 low-bit bytes holds weights c and c + 64 (or c + 32 and c + 96). A slice
// is 16 such columns: four runs of 16 weights that lie 32 apart, each with its own scale.
struct Q6_K {
    static constexpr int kParts = 4;
    static constexpr bool kOffset = false;
    __device__ static int block(int slice, int part) { return (slice >> 1) * 4 + part; }
    __device__ static int word(int slice, int) { return (slice & 1) * 4; }
    __device__ static void read(const uint8_t* row, int slice, Slice<4>& s) {
        const int half = slice >> 1 & 1, column = (slice & 1) * 16;
        const auto* b = row + size_t(slice >> 2) * 210;
        uint32_t low[2][4], high[4];
        fetch(b + 64 * half + column, low[0]);
        fetch(b + 64 * half + 32 + column, low[1]);
        fetch(b + 128 + 32 * half + column, high);
        const float d = half_at(b + 208);
        const auto* scales = reinterpret_cast<const int8_t*>(b + 192 + 8 * half + (slice & 1));
        for (int p = 0; p < 4; ++p) {
            for (int i = 0; i < 4; ++i) {
                const uint32_t v = (low[p & 1][i] >> 4 * (p >> 1) & each_byte(15)) | (high[i] >> 2 * p & each_byte(3)) << 4;
                s.q[p][i] = ((v | each_byte(128)) - each_byte(32)) ^ each_byte(128); // v - 32 in every byte
            }
            s.scale[p] = d * float(scales[2 * p]);
        }
    }
};

// Superblock of 256: FP16 scale, 16 x 2 high and 8 x 4 low bits of the scales (+ 32), 128 bytes with indices into a
// table of 16 values, 32 weights in 16 bytes: low nibbles, then high nibbles.
struct IQ4_XS : Halves {
    __device__ static uint32_t values(uint32_t index) {
        // -127 -104 -83 -65 -49 -35 -22 -10 1 13 25 38 53 69 89 113
        const uint32_t pick = index & each_byte(7), upper = (index >> 3 & each_byte(1)) * 255;
        return (__builtin_amdgcn_perm(0xF6EADDCFu, 0xBFAD9881u, pick) & ~upper) |
               (__builtin_amdgcn_perm(0x71594535u, 0x26190D01u, pick) & upper);
    }
    __device__ static void read(const uint8_t* row, int slice, Slice<2>& s) {
        const auto* b = row + size_t(slice >> 2) * 136;
        uint32_t head[2], v[8];
        fetch(b, head);
        fetch(b + 8 + 32 * (slice & 3), v);
        for (int p = 0; p < 2; ++p) {
            const int i = (slice & 3) * 2 + p;
            for (int k = 0; k < 4; ++k) {
                s.q[p][k] = values(v[4 * p + k] & each_byte(15));
                s.q[p][k + 4] = values(v[4 * p + k] >> 4 & each_byte(15));
            }
            const int scale = int(bits(head[1], 4 * i, 4) | bits(head[0], 16 + 2 * i, 2) << 4) - 32;
            s.scale[p] = half_at(b) * float(scale);
        }
    }
};

// Blocks of 32: FP16 scale, 16 bytes with indices into the table of IQ4_XS, weights 0-15 in the low nibbles.
struct IQ4_NL : Halves {
    __device__ static void read(const uint8_t* row, int slice, Slice<2>& s) {
        uint32_t v[2][4];
        block_pair(row, slice, s.scale, v);
        for (int p = 0; p < 2; ++p)
            for (int i = 0; i < 4; ++i) {
                s.q[p][i] = IQ4_XS::values(v[p][i] & each_byte(15));
                s.q[p][i + 4] = IQ4_XS::values(v[p][i] >> 4 & each_byte(15));
            }
    }
};

// Blocks of 64: FP16 scale, 16 bytes with two bits a weight, + 1.
struct Q2_0 : Halves {
    static constexpr bool kOffset = true;
    __device__ static void read(const uint8_t* row, int slice, Slice<2>& s) {
        const auto* b = row + size_t(slice) * 18;
        uint32_t v[4];
        fetch(b + 2, v);
        for (int i = 0; i < 16; ++i) {
            const uint32_t four = v[i / 4] >> 8 * (i % 4);
            const uint32_t two = (four & 15) | (four << 12 & 0xf0000);
            s.q[i / 8][i % 8] = (two | two << 6) & each_byte(3);
        }
        s.scale[0] = s.scale[1] = half_at(b);
        s.offset[0] = s.offset[1] = -s.scale[0];
    }
};

// The formats below look up groups of weights in a codebook. A kernel copies it to the LDS first, see Codes.
// v: four magnitudes from 1 to 127. signs: bit i of the low four makes byte i negative.
__device__ __forceinline__ uint32_t with_signs(uint32_t v, uint32_t signs) {
    const uint32_t minus = (signs & 15) * 0x00204081u & each_byte(1);
    return (v ^ minus * 255) + minus; // No carry between bytes: v is never 0.
}

// Superblock of 256: FP16 scale, 32 index bytes, 32 sign bytes, 8 x 4 high index bits in pairs, 16 x 4 scale bits.
struct IQ2_S {
    static constexpr int kParts = 4;
    static constexpr bool kOffset = false;
    static constexpr int kCodes = 1024;
    __device__ static uint32_t code(int i) { return kIq2sCodes[i]; }
    __device__ static int block(int slice, int part) { return slice * 2 + part / 2; }
    __device__ static int word(int, int part) { return part % 2 * 4; }
    __device__ static void read(const uint8_t* row, int slice, Slice<4>& s, const uint32_t* codes) {
        const int j = slice & 3;
        const auto* b = row + size_t(slice >> 2) * 82;
        uint32_t index[2], signs[2];
        fetch(b + 2 + 8 * j, index);
        fetch(b + 34 + 8 * j, signs);
        const uint32_t high = *reinterpret_cast<const uint16_t*>(b + 66 + 2 * j), scale = *reinterpret_cast<const uint16_t*>(b + 74 + 2 * j);
        const float d = 0.25f * half_at(b);
        for (int i = 0; i < 8; ++i) {
            const uint32_t two = codes[bits(index[i / 4], 8 * (i % 4), 8) | bits(high, 2 * i, 2) << 8], sign = signs[i / 4] >> 8 * (i % 4);
            const auto values = [](uint32_t pick) { return __builtin_amdgcn_perm(0, 0x002b1908u, pick); };
            s.q[i / 2][i % 2 * 2] = with_signs(values(two & each_byte(15)), sign);
            s.q[i / 2][i % 2 * 2 + 1] = with_signs(values(two >> 4 & each_byte(15)), sign >> 4);
        }
        for (int p = 0; p < 4; ++p) s.scale[p] = d * (0.5f + float(bits(scale, 4 * p, 4)));
    }
};

// Superblock of 256: FP16 scale, 64 index bytes, 8 words with 4 x 7 signs and a scale. The eighth sign makes their number even.
struct IQ3_XXS : Halves {
    static constexpr int kCodes = 256;
    __device__ static uint32_t code(int i) { return kIq3xxsCodes[i]; }
    __device__ static void read(const uint8_t* row, int slice, Slice<2>& s, const uint32_t* codes) {
        const int j = slice & 3;
        const auto* b = row + size_t(slice >> 2) * 98;
        uint32_t index[4], tail[2];
        fetch(b + 2 + 16 * j, index);
        fetch(b + 66 + 8 * j, tail);
        const float d = 0.5f * half_at(b);
        for (int p = 0; p < 2; ++p) {
            for (int i = 0; i < 4; ++i) {
                const uint32_t seven = bits(tail[p], 7 * i, 7), high = seven >> 4 | (__popc(seven) & 1) << 3;
                const uint32_t pair = index[p * 2 + i / 2] >> 16 * (i % 2);
                s.q[p][2 * i] = with_signs(codes[pair & 255], seven);
                s.q[p][2 * i + 1] = with_signs(codes[bits(pair, 8, 8)], high);
            }
            s.scale[p] = d * (0.5f + float(tail[p] >> 28));
        }
    }
};

// Superblock of 256: FP16 scale, 64 index bytes, 64 ninth index bits, 32 sign bytes, 8 x 4 scale bits.
struct IQ3_S : Halves {
    static constexpr int kCodes = 512;
    __device__ static uint32_t code(int i) { return kIq3sCodes[i]; }
    __device__ static void read(const uint8_t* row, int slice, Slice<2>& s, const uint32_t* codes) {
        const int j = slice & 3;
        const auto* b = row + size_t(slice >> 2) * 110;
        uint32_t index[4], signs[2];
        fetch(b + 2 + 16 * j, index);
        fetch(b + 74 + 8 * j, signs);
        const uint32_t high = *reinterpret_cast<const uint16_t*>(b + 66 + 2 * j), scale = b[106 + j];
        for (int i = 0; i < 16; ++i)
            s.q[i / 8][i % 8] = with_signs(codes[bits(index[i / 4], 8 * (i % 4), 8) | bits(high, i, 1) << 8], signs[i / 8] >> 4 * (i % 8));
        for (int p = 0; p < 2; ++p) s.scale[p] = half_at(b) * float(1 + 2 * bits(scale, 4 * p, 4));
    }
};

// Codebook of a format in the LDS, empty for the others:
//   __shared__ Codes<Format> codes;  codes.load();  read_slice<Format>(row, slice, s, codes);
template <typename Format> concept Coded = requires { Format::kCodes; };
template <typename Format>
struct Codes {
    __device__ void load() {}
};
template <Coded Format>
struct Codes<Format> {
    uint32_t v[Format::kCodes];
    __device__ __forceinline__ void load() {
        for (int i = threadIdx.x; i < Format::kCodes; i += blockDim.x) v[i] = Format::code(i);
        __syncthreads();
    }
};
template <typename Format>
__device__ __forceinline__ void read_slice(const uint8_t* row, int slice, Slice<Format::kParts>& s, const Codes<Format>& codes) {
    if constexpr (Coded<Format>) Format::read(row, slice, s, codes.v);
    else Format::read(row, slice, s);
}
} // namespace rdna4::kernels::slices
