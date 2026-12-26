// The GGUF block layouts of include/rdna4/kernels/quant.hpp: known codes packed by hand, read back by the dequantizer.
#include <rdna4/kernels/quant.hpp>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace rdna4::kernels;

namespace {

int g_fail = 0;
#define CHECK(cond, ...)                                                    \
    do {                                                                    \
        if (!(cond)) {                                                      \
            ++g_fail;                                                       \
            std::fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);       \
            std::fprintf(stderr, __VA_ARGS__);                              \
            std::fprintf(stderr, "\n");                                     \
        }                                                                   \
    } while (0)

void fp16_tests() {
    int bad = 0;
    for (std::uint32_t h = 0; h < 65536; ++h) {
        const auto hh = static_cast<std::uint16_t>(h);
        if ((hh & 0x7C00u) == 0x7C00u && (hh & 0x3FFu)) continue;   // NaN payloads
        if (fp32_to_fp16(fp16_to_fp32(hh)) != hh) ++bad;
    }
    CHECK(bad == 0, "fp16 round trip: %d mismatches", bad);
    // ties to even and overflow
    CHECK(fp32_to_fp16(1.0f + 1.0f / 2048.0f) == 0x3C00, "tie to even down");
    CHECK(fp32_to_fp16(1.0f + 3.0f / 2048.0f) == 0x3C02, "tie to even up");
    CHECK(fp32_to_fp16(65519.0f) == 0x7BFF && fp32_to_fp16(65520.0f) == 0x7C00, "overflow edge");
    CHECK(fp32_to_fp16(std::ldexp(1.0f, -25)) == 0x0000 && fp32_to_fp16(std::ldexp(1.5f, -25)) == 0x0001, "subnormal edge");
    CHECK(fp32_to_fp16(std::ldexp(1023.5f, -24)) == 0x0400, "subnormal rounds to min normal");
}

void packing_tests() {
    // Q4_0: d = 1, codes 0..15 -> -8..7
    BlockQ4_0 b4{};
    b4.d = fp32_to_fp16(1.0f);
    for (int j = 0; j < 16; ++j) b4.qs[j] = static_cast<std::uint8_t>(j | ((15 - j) << 4));
    double y[256];
    CHECK(dequantize_row(QType::Q4_0, &b4, y, 32), "q4_0 dequant");
    for (int j = 0; j < 16; ++j) CHECK(y[j] == j - 8 && y[j + 16] == 7 - j, "q4_0 value %d", j);
    // Q6_K: every code 32 + (l % 7) - 3 with scales 1..16 and d = 0.5
    BlockQ6_K b6{};
    b6.d = fp32_to_fp16(0.5f);
    for (int i = 0; i < 16; ++i) b6.scales[i] = static_cast<std::int8_t>(i + 1);
    std::vector<int> codes(256);
    for (int i = 0; i < 256; ++i) codes[static_cast<std::size_t>(i)] = (i * 37 + 11) % 64;
    for (int i = 0; i < 256; ++i) { // Runs of 32: low nibbles of two byte rows, then their high nibbles.
        const int half = i / 128, run = i / 32 % 4, code = codes[static_cast<std::size_t>(i)];
        b6.ql[half * 64 + run % 2 * 32 + i % 32] |= static_cast<std::uint8_t>((code & 15) << (run / 2 * 4));
        b6.qh[half * 32 + i % 32] |= static_cast<std::uint8_t>((code >> 4) << (run * 2));
    }
    CHECK(dequantize_row(QType::Q6_K, &b6, y, 256), "q6_k dequant");
    for (int i = 0; i < 256; ++i) {
        const int sc = b6.scales[i / 16];
        CHECK(y[i] == 0.5 * sc * (codes[static_cast<std::size_t>(i)] - 32), "q6_k value %d", i);
    }
    // Q4_K: scales 6-bit packing round trip for sub-blocks 0..7
    BlockQ4_K bk{};
    bk.d = fp32_to_fp16(1.0f);
    bk.dmin = fp32_to_fp16(0.25f);
    const int scv[8] = {1, 63, 17, 32, 5, 60, 44, 2}, mnv[8] = {0, 7, 63, 1, 33, 12, 9, 50};
    for (int j = 0; j < 4; ++j) {
        bk.scales[j] = static_cast<std::uint8_t>((scv[j] & 63) | ((scv[j + 4] >> 4) << 6));
        bk.scales[j + 4] = static_cast<std::uint8_t>((mnv[j] & 63) | ((mnv[j + 4] >> 4) << 6));
        bk.scales[j + 8] = static_cast<std::uint8_t>((scv[j + 4] & 0xF) | ((mnv[j + 4] & 0xF) << 4));
    }
    for (int j = 0; j < 8; ++j) {
        std::uint8_t s, m;
        get_scale_min_k4(j, bk.scales, s, m);
        CHECK(s == scv[j] && m == mnv[j], "q4_k scale pack %d: %d/%d", j, s, m);
    }
    for (int i = 0; i < 128; ++i) bk.qs[i] = static_cast<std::uint8_t>(i & 0xFF);
    CHECK(dequantize_row(QType::Q4_K, &bk, y, 256), "q4_k dequant");
    for (int i = 0; i < 256; ++i) {
        const int sb = i / 32, chunk = i / 64, l = i % 32;
        const int code = (i % 64) < 32 ? (bk.qs[32 * chunk + l] & 0xF) : (bk.qs[32 * chunk + l] >> 4);
        CHECK(y[i] == 1.0 * scv[sb] * code - 0.25 * mnv[sb], "q4_k value %d", i);
    }
    // Q5_K: same 6-bit scale/min packing as Q4_K, 5-bit codes = low nibble (qs) + bit 2*chunk / 2*chunk+1 of qh[l]
    BlockQ5_K b5{};
    b5.d = fp32_to_fp16(0.5f);
    b5.dmin = fp32_to_fp16(0.125f);
    std::memcpy(b5.scales, bk.scales, sizeof b5.scales);
    std::vector<int> c5(256);
    for (int i = 0; i < 256; ++i) c5[static_cast<std::size_t>(i)] = (i * 13 + 5) % 32;
    for (int chunk = 0; chunk < 4; ++chunk)
        for (int l = 0; l < 32; ++l) {
            const int lo = c5[static_cast<std::size_t>(64 * chunk + l)], hi = c5[static_cast<std::size_t>(64 * chunk + 32 + l)];
            b5.qs[32 * chunk + l] = static_cast<std::uint8_t>((lo & 0xF) | ((hi & 0xF) << 4));
            b5.qh[l] = static_cast<std::uint8_t>(b5.qh[l] | ((lo >> 4) << (2 * chunk)) | ((hi >> 4) << (2 * chunk + 1)));
        }
    CHECK(dequantize_row(QType::Q5_K, &b5, y, 256), "q5_k dequant");
    for (int i = 0; i < 256; ++i) {
        const int sb = i / 32;
        CHECK(y[i] == 0.5 * scv[sb] * c5[static_cast<std::size_t>(i)] - 0.125 * mnv[sb], "q5_k value %d", i);
    }
    // Q8_0: d * int8 code, full signed range
    BlockQ8_0 b8{};
    b8.d = fp32_to_fp16(0.25f);
    for (int j = 0; j < 32; ++j) b8.qs[j] = static_cast<std::int8_t>(j * 8 - 127);
    CHECK(dequantize_row(QType::Q8_0, &b8, y, 32), "q8_0 dequant");
    for (int j = 0; j < 32; ++j) CHECK(y[j] == 0.25 * (j * 8 - 127), "q8_0 value %d", j);
    // IQ4_XS: scale -32 bias and codebook
    BlockIQ4_XS bx{};
    bx.d = fp32_to_fp16(2.0f);
    bx.scales_h = 0;
    for (int i = 0; i < 4; ++i) bx.scales_l[i] = 0x11;   // ls = 1 -> dl = 2 * (1 - 32)
    for (int i = 0; i < 128; ++i) bx.qs[i] = static_cast<std::uint8_t>((i % 16) | ((15 - i % 16) << 4));
    CHECK(dequantize_row(QType::IQ4_XS, &bx, y, 256), "iq4_xs dequant");
    CHECK(y[0] == 2.0 * -31 * kIq4nlValues[0] && y[16] == 2.0 * -31 * kIq4nlValues[15], "iq4_xs values");
    // Plain numbers
    const float plain[3] = {0.15625f, -3.0f, 65504.0f};
    CHECK(dequantize_row(QType::F32, plain, y, 3) && y[0] == 0.15625 && y[1] == -3 && y[2] == 65504, "f32 row");
    const std::uint16_t halves[3] = {fp32_to_fp16(0.15625f), fp32_to_fp16(-3.0f), 0x7bff}, brains[3] = {0x3e20, 0xc040, 0x0000};
    CHECK(dequantize_row(QType::F16, halves, y, 3) && y[0] == 0.15625 && y[1] == -3 && y[2] == 65504, "f16 row");
    CHECK(dequantize_row(QType::BF16, brains, y, 3) && y[0] == 0.15625 && y[1] == -3 && y[2] == 0, "bf16 row");
    CHECK(row_bytes(QType::BF16, 100) == 200, "row bytes bf16");
    CHECK(!dequantize_row(QType::Q4_K, &bk, y, 100), "reject non-multiple k");
    CHECK(row_bytes(QType::Q6_K, 2560) == 10 * 210 && row_bytes(QType::Q8_0, 2816) == 88 * 34, "row bytes");
    CHECK(row_bytes(QType::Q4_K, 2560) == 10 * 144 && row_bytes(QType::Q5_K, 2560) == 10 * 176, "row bytes K");
}

} // namespace

int main() {
    fp16_tests();
    packing_tests();
    return g_fail ? 1 : 0;
}
