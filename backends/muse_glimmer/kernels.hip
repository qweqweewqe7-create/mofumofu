#include "kernels.hpp"

#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace mg {

using g4::block_q4_K;
using g4::block_q8_1;
using g4::fp16_to_fp32;
using g4::fp32_to_fp16;
using g4::get_scale_min_k4;

__device__ __forceinline__ float warp_sum32(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ float warp_max32(float v) {
    v = fmaxf(v, __shfl_xor(v, 16, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ int32_t warp_sum32_i32(int32_t v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

__device__ __forceinline__ uint4 load_u128_unaligned(const void * ptr) {
    uint4 out;
    __builtin_memcpy(&out, ptr, sizeof(out));
    return out;
}

__device__ __forceinline__ int32_t sdot4_i32(int32_t a, int32_t b, int32_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sudot4(true, a, true, b, c, false);
#else
    (void)a; (void)b;
    return c;
#endif
}

// ---- FP8 E4M3 helpers (MOFU_MUSE_FP8 prefill) ----
// gfx12 v_cvt_pk_fp8_f32 is OCP E4M3: 448 -> 0x7e (the largest finite code), larger values saturate to it.
constexpr float kFp8Max = 448.0f;
constexpr float kFp8MinAmax = 1e-30f; // floor so kFp8Max / a never overflows FP32 to Inf

__device__ __forceinline__ float fp8_inv_scale(float a) { return (a > kFp8MinAmax) ? (kFp8Max / a) : 0.0f; }
__device__ __forceinline__ float fp8_scale(float a) { return (a > kFp8MinAmax) ? (a / kFp8Max) : 0.0f; }

__device__ __forceinline__ uint32_t fp8_pack_lo(float a, float b) {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint32_t>(__builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0, false));
#else
    (void)a; (void)b;
    return 0u;
#endif
}

__device__ __forceinline__ uint32_t fp8_pack_hi(float a, float b, uint32_t old) {
#if defined(__HIP_DEVICE_COMPILE__)
    return static_cast<uint32_t>(__builtin_amdgcn_cvt_pk_fp8_f32(a, b, static_cast<int>(old), true));
#else
    (void)a; (void)b;
    return old;
#endif
}

// One 256-wide K block of tile row `row` (absolute row of the tiled matrix, kb_per_row = K / 256) from 32 lanes x 8
// consecutive values (lane l holds K offsets 8l .. 8l + 7): per-block amax scale, E4M3 codes, scale = amax / 448.
__device__ __forceinline__ void store_fp8_block256(Fp8Tile256 * tiles, int32_t kb_per_row, int32_t row, int32_t kb,
                                                   int lane, const float (&v)[8]) {
    float a = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) a = fmaxf(a, fabsf(v[j]));
    a = warp_max32(a);
    const float isc = fp8_inv_scale(a);
    uint32_t u0 = fp8_pack_lo(v[0] * isc, v[1] * isc);
    u0 = fp8_pack_hi(v[2] * isc, v[3] * isc, u0);
    uint32_t u1 = fp8_pack_lo(v[4] * isc, v[5] * isc);
    u1 = fp8_pack_hi(v[6] * isc, v[7] * isc, u1);
    Fp8Tile256 & t = tiles[static_cast<size_t>(row >> 7) * kb_per_row + kb];
    const int c = lane * 8;
    *reinterpret_cast<uint2 *>(&t.q[c >> 6][row & 127][c & 63]) = make_uint2(u0, u1);
    if (lane == 0) t.sc[row & 127] = fp8_scale(a);
}

// ---- 1. Token embedding Q4_K lookup + weightless RMSNorm + fused layer-0 attn_norm ----
// Grid: (M), Block: 256 (8 warps). Works for any dim multiple of 256 (Muse-Glimmer: 6656 = 26 * 256).
__global__ __launch_bounds__(256) void k_embd_rms_norm_q4k(
    const block_q4_K * __restrict__ tok_embd,
    const int32_t * __restrict__ tokens,
    const float * __restrict__ attn0_norm_w,
    float * __restrict__ x_out,
    block_q8_1 * __restrict__ q8_out,
    uint16_t * __restrict__ f16_out,
    int32_t dim,
    float eps,
    Fp8Tile256 * __restrict__ fp8_out,
    int32_t fp8_row0) {
    __shared__ float s_warp[8];
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int nb = dim >> 8; // dim / 256
    const block_q4_K * row = tok_embd ? tok_embd + static_cast<size_t>(tokens[m]) * nb : nullptr;
    float * xrow = x_out + static_cast<size_t>(m) * dim;

    // Pass 1: dequantize Q4_K row into xrow and accumulate sum-of-squares. Without a table xrow holds the embedding.
    float ss0 = 0.0f;
    for (int ib = 0; ib < nb; ++ib) {
        if (!row) {
            const float v = xrow[ib * 256 + tid];
            ss0 += v * v;
            continue;
        }
        const block_q4_K & b = row[ib];
        const float d = fp16_to_fp32(b.d);
        const float dmin = fp16_to_fp32(b.dmin);
        // tid in 0..255 maps to element tid inside the 256-element superblock:
        // chunk = tid / 64 (0..3), half = (tid / 32) & 1 (0=low nib, 1=high nib), j = tid & 31
        const int chunk = tid >> 6;
        const int is_hi = (tid >> 5) & 1;
        const int j = tid & 31;
        uint8_t sc, mn;
        get_scale_min_k4(chunk * 2 + is_hi, b.scales, sc, mn);
        const uint8_t byte = b.qs[chunk * 32 + j];
        const int q = is_hi ? (byte >> 4) : (byte & 0x0F);
        const float v = d * static_cast<float>(sc) * static_cast<float>(q) - dmin * static_cast<float>(mn);
        xrow[ib * 256 + tid] = v;
        ss0 += v * v;
    }
    ss0 = warp_sum32(ss0);
    if (lane == 0) s_warp[wid] = ss0;
    __syncthreads();
    float inv0 = 0.0f;
    if (wid == 0) {
        float sum = (lane < 8) ? s_warp[lane] : 0.0f;
        sum = warp_sum32(sum);
        if (lane == 0) s_warp[0] = rsqrtf(sum / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    inv0 = s_warp[0];

    // Pass 2: apply weightless embd_norm -> store xrow, accumulate ss1 for layer-0 attn_norm
    float ss1 = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float v = xrow[i] * inv0;
        xrow[i] = v;
        ss1 += v * v;
    }
    if (!attn0_norm_w) return;
    ss1 = warp_sum32(ss1);
    __syncthreads(); // ensure every wave has read inv_post from s_warp[0] before reusing s_warp
    if (lane == 0) s_warp[wid] = ss1;
    __syncthreads();
    if (wid == 0) {
        float sum = (lane < 8) ? s_warp[lane] : 0.0f;
        sum = warp_sum32(sum);
        if (lane == 0) s_warp[0] = rsqrtf(sum / static_cast<float>(dim) + eps);
    }
    __syncthreads();
    const float inv1 = s_warp[0];

    // Pass 3: write attn0_norm output as Q8_1 (32 elems per warp!) and/or F16, or FP8 tiles (256 elems per warp)
    if (fp8_out) {
        for (int b = wid; b < nb; b += 8) {
            const int base = b * 256 + lane * 8;
            float v[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = xrow[base + j] * inv1 * attn0_norm_w[base + j];
            store_fp8_block256(fp8_out, nb, fp8_row0 + m, b, lane, v);
        }
    }
    const int n_blocks32 = dim >> 5;
    block_q8_1 * qrow = q8_out ? (q8_out + static_cast<size_t>(m) * n_blocks32) : nullptr;
    uint16_t * frow = f16_out ? (f16_out + static_cast<size_t>(m) * dim) : nullptr;
    for (int b32 = wid; b32 < n_blocks32; b32 += 8) {
        const int idx = b32 * 32 + lane;
        const float y = xrow[idx] * inv1 * attn0_norm_w[idx];
        if (frow) frow[idx] = fp32_to_fp16(y);
        if (qrow) {
            const float amax = warp_max32(fabsf(y));
            const float d = amax / 127.0f;
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(y * inv_d);
            q = max(-127, min(127, q));
            const int32_t sum_q = warp_sum32_i32(q);
            qrow[b32].qs[lane] = static_cast<int8_t>(q);
            if (lane == 0) {
                qrow[b32].d = d;
                qrow[b32].s = d * static_cast<float>(sum_q);
                qrow[b32].pad[0] = 0;
                qrow[b32].pad[1] = 0;
            }
        }
    }
}

void launch_embd_rms_norm_q4k(
    hipStream_t stream,
    const void * tok_embd_q4k,
    const int32_t * tokens_dev,
    const float * attn0_norm_w,
    float * x_out,
    block_q8_1 * q8_out,
    uint16_t * f16_out,
    int32_t M,
    int32_t dim,
    float eps,
    Fp8Tile256 * fp8_out,
    int32_t fp8_row0) {
    if (M <= 0) return;
    k_embd_rms_norm_q4k<<<dim3(M), dim3(256), 0, stream>>>(
        static_cast<const block_q4_K *>(tok_embd_q4k),
        tokens_dev, attn0_norm_w, x_out, q8_out, f16_out, dim, eps, fp8_out, fp8_row0);
}

// ---- KV cache access (FP16 or Q8_0, kv_q8.hpp) ----
// Both formats are addressed by cell = kvh * cache_cap + slot; a Q8 cache keeps its scale plane behind the codes.
template <bool Q8>
struct KvReader {
    const unsigned char * data;
    const uint16_t * scales; // Q8 only

    __device__ __forceinline__ KvReader(const void * cache, size_t first_cell, size_t cells)
        : data(static_cast<const unsigned char *>(cache) + first_cell * 128 * (Q8 ? 1 : 2)),
          scales(reinterpret_cast<const uint16_t *>(static_cast<const unsigned char *>(cache) +
                                                    rdna4::kvq8::scale_offset(cells, 128)) + first_cell * 4) {}

    // 8 values at d (a multiple of 8) as stored. Expansion is separate so a prefetched tile is not touched
    // (and its load latency not waited for) until it is consumed.
    struct Raw {
        uint4 v;
        uint16_t scale;
    };
    __device__ __forceinline__ Raw load(int slot, int d) const {
        const size_t off = static_cast<size_t>(slot) * 128 + d;
        Raw r{};
        if constexpr (Q8) {
            const uint2 q = *reinterpret_cast<const uint2 *>(data + off);
            r.v = make_uint4(q.x, q.y, 0, 0);
            r.scale = scales[static_cast<size_t>(slot) * 4 + (d >> 5)];
        } else {
            r.v = *reinterpret_cast<const uint4 *>(data + off * 2);
        }
        return r;
    }
    static __device__ __forceinline__ uint4 fp16(const Raw & r) {
        if constexpr (Q8) return rdna4::kvq8::expand8_fp16(make_uint2(r.v.x, r.v.y), r.scale);
        else return r.v;
    }
};

// Store 4 adjacent values per lane (d = 4 * lane) of one 128-value row; every group of 32 values spans 8 lanes.
template <bool Q8>
__device__ __forceinline__ void kv_store4(void * cache, size_t cell, size_t cells, int lane,
                                          float v0, float v1, float v2, float v3) {
    if constexpr (Q8) {
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        const uint16_t scale = rdna4::kvq8::encode_scale(amax);
        const float inv = rdna4::kvq8::inverse_scale(scale);
        const int8_t q[4] = {rdna4::kvq8::encode_value(v0, inv), rdna4::kvq8::encode_value(v1, inv),
                             rdna4::kvq8::encode_value(v2, inv), rdna4::kvq8::encode_value(v3, inv)};
        uint32_t word;
        __builtin_memcpy(&word, q, sizeof(word));
        auto * bytes = static_cast<unsigned char *>(cache);
        reinterpret_cast<uint32_t *>(bytes + cell * 128)[lane] = word;
        if ((lane & 7) == 0)
            reinterpret_cast<uint16_t *>(bytes + rdna4::kvq8::scale_offset(cells, 128))[cell * 4 + (lane >> 3)] = scale;
    } else {
        uint16_t * dst = static_cast<uint16_t *>(cache) + cell * 128 + lane * 4;
        dst[0] = fp32_to_fp16(v0);
        dst[1] = fp32_to_fp16(v1);
        dst[2] = fp32_to_fp16(v2);
        dst[3] = fp32_to_fp16(v3);
    }
}

// ---- 2. QK-Norm + NORM RoPE (SWA only, NoPE on global) + KV cache store ----
// Grid: (q_head_count + n_kv_heads, M), Block: 32 (1 wave32 per head, D=128 -> 4 elems/lane = 2 adjacent pairs/lane!)
template <bool Q8>
__global__ __launch_bounds__(32) void k_qknorm_rope_kv_store(
    float * __restrict__ Q,
    const float * __restrict__ K_in,
    const float * __restrict__ V_in,
    const float * __restrict__ q_norm_w,
    const float * __restrict__ k_norm_w,
    const int32_t * __restrict__ positions,
    void * __restrict__ k_cache,
    void * __restrict__ v_cache,
    int32_t q_head_count,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t cache_cap,
    bool is_swa_ring,
    bool use_rope,
    float eps,
    float freq_base) {
    const int h_idx = blockIdx.x;
    const int m = blockIdx.y;
    const int lane = threadIdx.x; // 0..31
    const int pos = positions[m];

    // Each lane owns 4 contiguous elements: d = 4*lane + {0,1,2,3} (pairs (2*lane, 2*lane+1))
    const int d0 = lane * 4;
    if (h_idx < q_head_count) {
        float * qh = Q + (static_cast<size_t>(m) * q_head_count + h_idx) * head_dim;
        float v0 = qh[d0 + 0], v1 = qh[d0 + 1], v2 = qh[d0 + 2], v3 = qh[d0 + 3];
        const float ss = warp_sum32(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
        const float inv = rsqrtf(ss / static_cast<float>(head_dim) + eps);
        v0 *= inv * q_norm_w[d0 + 0];
        v1 *= inv * q_norm_w[d0 + 1];
        v2 *= inv * q_norm_w[d0 + 2];
        v3 *= inv * q_norm_w[d0 + 3];
        if (use_rope) {
            const float inv_dim = -2.0f / static_cast<float>(head_dim);
            const float th0 = static_cast<float>(pos) * powf(freq_base, static_cast<float>(lane * 2 + 0) * inv_dim);
            const float th1 = static_cast<float>(pos) * powf(freq_base, static_cast<float>(lane * 2 + 1) * inv_dim);
            float s0, c0, s1, c1;
            __sincosf(th0, &s0, &c0);
            __sincosf(th1, &s1, &c1);
            const float r0 = v0 * c0 - v1 * s0;
            const float r1 = v0 * s0 + v1 * c0;
            const float r2 = v2 * c1 - v3 * s1;
            const float r3 = v2 * s1 + v3 * c1;
            v0 = r0; v1 = r1; v2 = r2; v3 = r3;
        }
        qh[d0 + 0] = v0; qh[d0 + 1] = v1; qh[d0 + 2] = v2; qh[d0 + 3] = v3;
    } else {
        const int kvh = h_idx - q_head_count;
        if (kvh >= n_kv_heads) return;
        const int slot = is_swa_ring ? (pos % cache_cap) : pos;
        const size_t cell = static_cast<size_t>(kvh) * cache_cap + slot;
        const size_t cells = static_cast<size_t>(n_kv_heads) * cache_cap;

        const float * kh = K_in + (static_cast<size_t>(m) * n_kv_heads + kvh) * head_dim;
        float v0 = kh[d0 + 0], v1 = kh[d0 + 1], v2 = kh[d0 + 2], v3 = kh[d0 + 3];
        const float ss = warp_sum32(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
        const float inv = rsqrtf(ss / static_cast<float>(head_dim) + eps);
        v0 *= inv * k_norm_w[d0 + 0];
        v1 *= inv * k_norm_w[d0 + 1];
        v2 *= inv * k_norm_w[d0 + 2];
        v3 *= inv * k_norm_w[d0 + 3];
        if (use_rope) {
            const float inv_dim = -2.0f / static_cast<float>(head_dim);
            const float th0 = static_cast<float>(pos) * powf(freq_base, static_cast<float>(lane * 2 + 0) * inv_dim);
            const float th1 = static_cast<float>(pos) * powf(freq_base, static_cast<float>(lane * 2 + 1) * inv_dim);
            float s0, c0, s1, c1;
            __sincosf(th0, &s0, &c0);
            __sincosf(th1, &s1, &c1);
            const float r0 = v0 * c0 - v1 * s0;
            const float r1 = v0 * s0 + v1 * c0;
            const float r2 = v2 * c1 - v3 * s1;
            const float r3 = v2 * s1 + v3 * c1;
            v0 = r0; v1 = r1; v2 = r2; v3 = r3;
        }
        kv_store4<Q8>(k_cache, cell, cells, lane, v0, v1, v2, v3);

        const float * vh = V_in + (static_cast<size_t>(m) * n_kv_heads + kvh) * head_dim;
        kv_store4<Q8>(v_cache, cell, cells, lane, vh[d0 + 0], vh[d0 + 1], vh[d0 + 2], vh[d0 + 3]);
    }
}

void launch_qknorm_rope_kv_store(
    hipStream_t stream,
    float * Q,
    const float * K_in,
    const float * V_in,
    const float * q_norm_w,
    const float * k_norm_w,
    const int32_t * positions_dev,
    void * k_cache,
    void * v_cache,
    bool kv_q8,
    int32_t M,
    int32_t q_head_count,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t cache_cap,
    bool is_swa_ring,
    bool use_rope,
    float eps,
    float freq_base) {
    if (M <= 0 || head_dim != 128) return;
    const auto launch = [&](auto fmt) {
        k_qknorm_rope_kv_store<decltype(fmt)::value><<<dim3(q_head_count + n_kv_heads, M), dim3(32), 0, stream>>>(
            Q, K_in, V_in, q_norm_w, k_norm_w, positions_dev, k_cache, v_cache,
            q_head_count, n_kv_heads, head_dim, cache_cap, is_swa_ring, use_rope, eps, freq_base);
    };
    if (kv_q8) launch(std::true_type{});
    else launch(std::false_type{});
}

// ---- 3. GQA-Grouped Split-K FlashDecode D=128 over the KV cache + fused sigmoid(gate) + Q8_1 quant ----
// Legacy per-head fallback for gqa_ratio > 16.
template <bool Q8>
__global__ __launch_bounds__(32) void k_flash_decode_d128_split(
    const float * __restrict__ Q,
    const void * __restrict__ k_cache,
    const void * __restrict__ v_cache,
    const int32_t * __restrict__ pos_dev,
    float * __restrict__ partial, // [rows][n_splits, q_head_count, 130] (0..127=o, 128=m, 129=l)
    size_t partial_row,
    int32_t q_head_start,
    int32_t q_head_count,
    int32_t gqa_ratio,
    int32_t n_kv_heads,
    int32_t cache_cap,
    int32_t swa_window,
    RowSplits splits) {
    const int qh_local = blockIdx.x;
    const int sp = blockIdx.y;
    const int row = blockIdx.z;
    const int n_splits = splits.n[row];
    if (sp >= n_splits) return;
    Q += static_cast<size_t>(row) * q_head_count * 128;
    partial += static_cast<size_t>(row) * partial_row;
    const int lane = threadIdx.x;
    const int d0 = lane * 4;

    const int pos = pos_dev[row];
    const int t_lo = (swa_window > 0 && pos >= swa_window) ? (pos - swa_window + 1) : 0;
    const int t_len = pos - t_lo + 1;
    const int per_split = (t_len + n_splits - 1) / n_splits;
    const int s_begin = t_lo + sp * per_split;
    const int s_end = min(pos + 1, s_begin + per_split);

    float * pout = partial + (static_cast<size_t>(sp) * q_head_count + qh_local) * 130;
    if (s_begin >= s_end) {
        pout[d0 + 0] = 0.0f; pout[d0 + 1] = 0.0f; pout[d0 + 2] = 0.0f; pout[d0 + 3] = 0.0f;
        if (lane == 0) { pout[128] = -1e30f; pout[129] = 0.0f; }
        return;
    }

    constexpr float kScale = 0.08838834764831845f; // 1 / sqrt(128)
    const float * qh = Q + static_cast<size_t>(qh_local) * 128;
    const float q0 = qh[d0 + 0] * kScale;
    const float q1 = qh[d0 + 1] * kScale;
    const float q2 = qh[d0 + 2] * kScale;
    const float q3 = qh[d0 + 3] * kScale;

    const int kvh = (q_head_start + qh_local) / gqa_ratio;
    const size_t head_cell = static_cast<size_t>(kvh) * cache_cap;
    const size_t cells = static_cast<size_t>(n_kv_heads) * cache_cap;
    const KvReader<Q8> k_head(k_cache, head_cell, cells);
    const KvReader<Q8> v_head(v_cache, head_cell, cells);

    float m_run = -1e30f;
    float l_run = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    const bool ring = (swa_window > 0);

    for (int t = s_begin; t < s_end; ++t) {
        const int slot = ring ? (t % cache_cap) : t;
        const uint4 k4 = KvReader<Q8>::fp16(k_head.load(slot, d0 & ~7));
        const uint2 k2 = (lane & 1) ? make_uint2(k4.z, k4.w) : make_uint2(k4.x, k4.y);
        const float k0 = fp16_to_fp32(k2.x & 0xFFFFu);
        const float k1 = fp16_to_fp32(k2.x >> 16);
        const float k2f = fp16_to_fp32(k2.y & 0xFFFFu);
        const float k3 = fp16_to_fp32(k2.y >> 16);
        const float score = warp_sum32(q0 * k0 + q1 * k1 + q2 * k2f + q3 * k3);

        const float m_new = fmaxf(m_run, score);
        const float alpha = __expf(m_run - m_new);
        const float p = __expf(score - m_new);
        l_run = l_run * alpha + p;

        const uint4 v4 = KvReader<Q8>::fp16(v_head.load(slot, d0 & ~7));
        const uint2 v2 = (lane & 1) ? make_uint2(v4.z, v4.w) : make_uint2(v4.x, v4.y);
        o0 = o0 * alpha + p * fp16_to_fp32(v2.x & 0xFFFFu);
        o1 = o1 * alpha + p * fp16_to_fp32(v2.x >> 16);
        o2 = o2 * alpha + p * fp16_to_fp32(v2.y & 0xFFFFu);
        o3 = o3 * alpha + p * fp16_to_fp32(v2.y >> 16);
        m_run = m_new;
    }

    pout[d0 + 0] = o0; pout[d0 + 1] = o1; pout[d0 + 2] = o2; pout[d0 + 3] = o3;
    if (lane == 0) { pout[128] = m_run; pout[129] = l_run; }
}

// GQA-grouped Split-K FlashDecode for gqa_ratio <= 16:
// Grid: (n_kv_heads, n_splits), Block: 256 (8 warps, each warp holds up to 2 Q heads sharing 1 KV head).
// Cooperative 16-token LDS tile loads each K/V vector from GDDR6 ONCE across all <=16 Q heads!
template <bool Q8>
__global__ __launch_bounds__(256) void k_flash_decode_d128_split_gqa(
    const float * __restrict__ Q,
    const void * __restrict__ k_cache,
    const void * __restrict__ v_cache,
    const int32_t * __restrict__ pos_dev,
    float * __restrict__ partial, // [rows][n_splits, q_head_count, 130]
    size_t partial_row,
    int32_t q_head_start,
    int32_t q_head_count,
    int32_t gqa_ratio,
    int32_t n_kv_heads,
    int32_t cache_cap,
    int32_t swa_window,
    RowSplits splits) {
    const int kvh = blockIdx.x;
    const int sp = blockIdx.y;
    const int row = blockIdx.z;
    const int n_splits = splits.n[row];
    if (sp >= n_splits) return; // rows of one verify step may sit in different split buckets
    Q += static_cast<size_t>(row) * q_head_count * 128;
    partial += static_cast<size_t>(row) * partial_row;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int d0 = lane * 4;

    const int qh_begin = max(0, kvh * gqa_ratio - q_head_start);
    const int qh_end = min(q_head_count, (kvh + 1) * gqa_ratio - q_head_start);
    if (qh_begin >= qh_end) return;

    const int qh_a = qh_begin + wid;
    const int qh_b = qh_begin + wid + 8;
    const bool has_a = (qh_a < qh_end);
    const bool has_b = (qh_b < qh_end);

    const int pos = pos_dev[row];
    const int t_lo = (swa_window > 0 && pos >= swa_window) ? (pos - swa_window + 1) : 0;
    const int t_len = pos - t_lo + 1;
    const int per_split = (t_len + n_splits - 1) / n_splits;
    const int s_begin = t_lo + sp * per_split;
    const int s_end = min(pos + 1, s_begin + per_split);

    if (s_begin >= s_end) {
        if (has_a) {
            float * pa = partial + (static_cast<size_t>(sp) * q_head_count + qh_a) * 130;
            pa[d0 + 0] = 0.0f; pa[d0 + 1] = 0.0f; pa[d0 + 2] = 0.0f; pa[d0 + 3] = 0.0f;
            if (lane == 0) { pa[128] = -1e30f; pa[129] = 0.0f; }
        }
        if (has_b) {
            float * pb = partial + (static_cast<size_t>(sp) * q_head_count + qh_b) * 130;
            pb[d0 + 0] = 0.0f; pb[d0 + 1] = 0.0f; pb[d0 + 2] = 0.0f; pb[d0 + 3] = 0.0f;
            if (lane == 0) { pb[128] = -1e30f; pb[129] = 0.0f; }
        }
        return;
    }

    constexpr float kScale = 0.08838834764831845f; // 1 / sqrt(128)
    float qa0 = 0.0f, qa1 = 0.0f, qa2 = 0.0f, qa3 = 0.0f;
    float qb0 = 0.0f, qb1 = 0.0f, qb2 = 0.0f, qb3 = 0.0f;
    if (has_a) {
        const float * qa = Q + static_cast<size_t>(qh_a) * 128 + d0;
        qa0 = qa[0] * kScale; qa1 = qa[1] * kScale; qa2 = qa[2] * kScale; qa3 = qa[3] * kScale;
    }
    if (has_b) {
        const float * qb = Q + static_cast<size_t>(qh_b) * 128 + d0;
        qb0 = qb[0] * kScale; qb1 = qb[1] * kScale; qb2 = qb[2] * kScale; qb3 = qb[3] * kScale;
    }

    float ma = -1e30f, la = 0.0f, oa0 = 0.0f, oa1 = 0.0f, oa2 = 0.0f, oa3 = 0.0f;
    float mb = -1e30f, lb = 0.0f, ob0 = 0.0f, ob1 = 0.0f, ob2 = 0.0f, ob3 = 0.0f;

    __shared__ __align__(16) uint16_t sK[16][128];
    __shared__ __align__(16) uint16_t sV[16][128];

    const size_t head_cell = static_cast<size_t>(kvh) * cache_cap;
    const size_t cells = static_cast<size_t>(n_kv_heads) * cache_cap;
    const KvReader<Q8> k_head(k_cache, head_cell, cells);
    const KvReader<Q8> v_head(v_cache, head_cell, cells);
    const bool ring = (swa_window > 0);
    const int ld_t = tid >> 4;        // 0..15
    const int ld_d = (tid & 15) * 8;  // 0, 8, ..., 120

    // Register double-buffering: the next 16-token K/V tile is fetched from VRAM while the current tile is
    // consumed from LDS, so each split no longer exposes one full DRAM latency per tile (arithmetic unchanged).
    typename KvReader<Q8>::Raw k_pref{};
    typename KvReader<Q8>::Raw v_pref{};
    auto fetch_tile = [&](int t_base) __attribute__((always_inline)) {
        if (ld_t < min(16, s_end - t_base)) {
            const int t = t_base + ld_t;
            const int slot = ring ? (t % cache_cap) : t;
            k_pref = k_head.load(slot, ld_d);
            v_pref = v_head.load(slot, ld_d);
        }
    };
    fetch_tile(s_begin);

    for (int t_base = s_begin; t_base < s_end; t_base += 16) {
        const int cnt = min(16, s_end - t_base);
        if (ld_t < cnt) {
            *reinterpret_cast<uint4 *>(&sK[ld_t][ld_d]) = KvReader<Q8>::fp16(k_pref);
            *reinterpret_cast<uint4 *>(&sV[ld_t][ld_d]) = KvReader<Q8>::fp16(v_pref);
        }
        __syncthreads();
        if (t_base + 16 < s_end) fetch_tile(t_base + 16);

        if (has_a) {
            for (int i = 0; i < cnt; ++i) {
                const uint2 k2 = *reinterpret_cast<const uint2 *>(&sK[i][d0]);
                const float k0 = fp16_to_fp32(k2.x & 0xFFFFu);
                const float k1 = fp16_to_fp32(k2.x >> 16);
                const float k2f = fp16_to_fp32(k2.y & 0xFFFFu);
                const float k3 = fp16_to_fp32(k2.y >> 16);

                const uint2 v2 = *reinterpret_cast<const uint2 *>(&sV[i][d0]);
                const float v0 = fp16_to_fp32(v2.x & 0xFFFFu);
                const float v1 = fp16_to_fp32(v2.x >> 16);
                const float v2f = fp16_to_fp32(v2.y & 0xFFFFu);
                const float v3 = fp16_to_fp32(v2.y >> 16);

                const float sa = warp_sum32(fmaf(qa0, k0, fmaf(qa1, k1, fmaf(qa2, k2f, qa3 * k3))));
                const float ma_new = fmaxf(ma, sa);
                const float aa = __expf(ma - ma_new);
                const float pa = __expf(sa - ma_new);
                la = fmaf(la, aa, pa);
                oa0 = fmaf(oa0, aa, pa * v0);
                oa1 = fmaf(oa1, aa, pa * v1);
                oa2 = fmaf(oa2, aa, pa * v2f);
                oa3 = fmaf(oa3, aa, pa * v3);
                ma = ma_new;

                if (has_b) {
                    const float sb = warp_sum32(fmaf(qb0, k0, fmaf(qb1, k1, fmaf(qb2, k2f, qb3 * k3))));
                    const float mb_new = fmaxf(mb, sb);
                    const float ab = __expf(mb - mb_new);
                    const float pb = __expf(sb - mb_new);
                    lb = fmaf(lb, ab, pb);
                    ob0 = fmaf(ob0, ab, pb * v0);
                    ob1 = fmaf(ob1, ab, pb * v1);
                    ob2 = fmaf(ob2, ab, pb * v2f);
                    ob3 = fmaf(ob3, ab, pb * v3);
                    mb = mb_new;
                }
            }
        }
        __syncthreads();
    }

    if (has_a) {
        float * pa = partial + (static_cast<size_t>(sp) * q_head_count + qh_a) * 130;
        pa[d0 + 0] = oa0; pa[d0 + 1] = oa1; pa[d0 + 2] = oa2; pa[d0 + 3] = oa3;
        if (lane == 0) { pa[128] = ma; pa[129] = la; }
    }
    if (has_b) {
        float * pb = partial + (static_cast<size_t>(sp) * q_head_count + qh_b) * 130;
        pb[d0 + 0] = ob0; pb[d0 + 1] = ob1; pb[d0 + 2] = ob2; pb[d0 + 3] = ob3;
        if (lane == 0) { pb[128] = mb; pb[129] = lb; }
    }
}

// Merge splits, multiply by sigmoid(gate), and quantize 4 Q8_1 blocks (128 elems) per Q head!
// Grid: (q_head_count), Block: 128 (4 warps, 1 warp per 32-element Q8_1 block!)
__global__ __launch_bounds__(128) void k_flash_decode_d128_merge_gated_q8(
    const float * __restrict__ partial,
    size_t partial_row,
    const float * __restrict__ gate,
    block_q8_1 * __restrict__ out_q8,
    int32_t q_head_count,
    RowSplits splits) {
    const int qh = blockIdx.x;
    const int row = blockIdx.y;
    const int n_splits = splits.n[row];
    partial += static_cast<size_t>(row) * partial_row;
    gate += static_cast<size_t>(row) * q_head_count * 128;
    out_q8 += static_cast<size_t>(row) * q_head_count * 4;
    const int tid = threadIdx.x; // 0..127 = element d within head
    const int wid = tid >> 5;    // 0..3 (which 32-elem Q8_1 block in this head)
    const int lane = tid & 31;

    float m_max = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float * p = partial + (static_cast<size_t>(sp) * q_head_count + qh) * 130;
        if (p[129] > 0.0f) m_max = fmaxf(m_max, p[128]);
    }
    float o = 0.0f;
    float l = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        const float * p = partial + (static_cast<size_t>(sp) * q_head_count + qh) * 130;
        const float ls = p[129];
        if (ls > 0.0f) {
            const float w = __expf(p[128] - m_max);
            o += p[tid] * w;
            l += ls * w;
        }
    }
    const float attn_v = (l > 0.0f) ? (o / l) : 0.0f;
    const float g_raw = gate[static_cast<size_t>(qh) * 128 + tid];
    const float sig = 1.0f / (1.0f + __expf(-g_raw));
    const float y = attn_v * sig;

    const float amax = warp_max32(fabsf(y));
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(y * inv_d);
    q = max(-127, min(127, q));
    const int32_t sum_q = warp_sum32_i32(q);

    block_q8_1 & dst = out_q8[qh * 4 + wid];
    dst.qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) {
        dst.d = d;
        dst.s = d * static_cast<float>(sum_q);
        dst.pad[0] = 0;
        dst.pad[1] = 0;
    }
}

void launch_flash_decode_d128_gated_q8_rows(
    hipStream_t stream,
    const float * Q,
    const float * gate,
    const void * k_cache,
    const void * v_cache,
    bool kv_q8,
    const int32_t * pos_dev,
    float * scratch_partial,
    size_t partial_row_floats,
    block_q8_1 * out_q8,
    int32_t M,
    const RowSplits & splits,
    int32_t q_head_start,
    int32_t q_head_count,
    int32_t total_q_heads,
    int32_t n_kv_heads,
    int32_t cache_cap,
    int32_t swa_window) {
    if (M <= 0 || M > kMaxDecodeRows) return;
    int32_t max_splits = 1;
    for (int32_t m = 0; m < M; ++m) max_splits = max(max_splits, splits.n[m]);
    const int32_t gqa_ratio = total_q_heads / n_kv_heads;
    const auto launch = [&](auto fmt) {
        constexpr bool Q8 = decltype(fmt)::value;
        if (gqa_ratio <= 16) {
            k_flash_decode_d128_split_gqa<Q8><<<dim3(n_kv_heads, max_splits, M), dim3(256), 0, stream>>>(
                Q, k_cache, v_cache, pos_dev, scratch_partial, partial_row_floats,
                q_head_start, q_head_count, gqa_ratio, n_kv_heads, cache_cap, swa_window, splits);
        } else {
            k_flash_decode_d128_split<Q8><<<dim3(q_head_count, max_splits, M), dim3(32), 0, stream>>>(
                Q, k_cache, v_cache, pos_dev, scratch_partial, partial_row_floats,
                q_head_start, q_head_count, gqa_ratio, n_kv_heads, cache_cap, swa_window, splits);
        }
    };
    if (kv_q8) launch(std::true_type{});
    else launch(std::false_type{});
    k_flash_decode_d128_merge_gated_q8<<<dim3(q_head_count, M), dim3(128), 0, stream>>>(
        scratch_partial, partial_row_floats, gate, out_q8, q_head_count, splits);
}

void launch_flash_decode_d128_gated_q8(
    hipStream_t stream,
    const float * Q,
    const float * gate,
    const void * k_cache,
    const void * v_cache,
    bool kv_q8,
    const int32_t * pos_dev,
    float * scratch_partial,
    block_q8_1 * out_q8,
    int32_t q_head_start,
    int32_t q_head_count,
    int32_t total_q_heads,
    int32_t n_kv_heads,
    int32_t cache_cap,
    int32_t swa_window,
    int32_t n_splits) {
    RowSplits sp{};
    sp.n[0] = n_splits;
    launch_flash_decode_d128_gated_q8_rows(
        stream, Q, gate, k_cache, v_cache, kv_q8, pos_dev, scratch_partial, 0, out_q8, 1, sp,
        q_head_start, q_head_count, total_q_heads, n_kv_heads, cache_cap, swa_window);
}

// ---- 4. Tiled GQA + RDNA4 WMMA FlashAttention-2 Prefill D=128 over the KV cache + sigmoid(gate) -> FP16 ----
using halfx8_t  = __attribute__((ext_vector_type(8))) _Float16;
using floatx8_t = __attribute__((ext_vector_type(8))) float;

__device__ __forceinline__ floatx8_t mg_wmma_f32_16x16x16_f16(halfx8_t a, halfx8_t b, floatx8_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    (void)a; (void)b;
    return c;
#endif
}

__device__ __forceinline__ float halfwarp_max16(float v) {
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    return v;
}

__device__ __forceinline__ float halfwarp_sum16(float v) {
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// Grid: (n_kv_heads * n_qh_groups, (M + 15) / 16), Block: 256 (8 warps = up to 8 GQA Q heads sharing 1 KV tile!)
// Each warp computes a 16-query-token x 128-dim output tile using RDNA4 gfx12 FP16->FP32 WMMA,
// achieving up to 16 Q-tokens x 8 Q-heads = 128x GDDR6 KV reuse per load!
// Fast: the next tile is read while this one is computed, and work that leaves the running sums as they are is skipped.
// Every value is added up in the same order, so the output is bitwise identical.
template <bool Q8, bool Fast, bool OUT8>
__global__ __launch_bounds__(256) void k_flash_prefill_d128_wmma_gated_f16(
    const float * __restrict__ Q,
    const float * __restrict__ gate,
    const void * __restrict__ k_cache,
    const void * __restrict__ v_cache,
    const int32_t * __restrict__ positions,
    uint16_t * __restrict__ out_f16,
    Fp8Tile256 * __restrict__ out_fp8,
    int32_t M,
    int32_t q_head_start,
    int32_t q_head_count,
    int32_t gqa_ratio,
    int32_t n_kv_heads,
    int32_t n_qh_groups,
    int32_t cache_cap,
    int32_t swa_window) {
    const int kvh = blockIdx.x / n_qh_groups;
    const int grp = blockIdx.x % n_qh_groups;
    const int q0 = blockIdx.y * 16;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int lane_i = lane & 15;
    const int lane_h = lane >> 4;
    const int q_base = lane_h * 8;

    const int qh_begin = max(0, kvh * gqa_ratio - q_head_start);
    const int qh_end = min(q_head_count, (kvh + 1) * gqa_ratio - q_head_start);
    const int grp_begin = qh_begin + grp * 8;
    if (grp_begin >= qh_end || q0 >= M) return;

    const int qh_local = grp_begin + wid;
    const bool head_active = (qh_local < qh_end);

    __shared__ int32_t s_qpos[16];
    __shared__ __align__(16) uint16_t sK[Fast ? 2 : 1][16][136];
    // Fast: value d of the keys is at [d % 8][d / 8 * 24]. A step of 8 values, as the loads write them, would be 96 words,
    // which sends the 16 lanes of a key to the same LDS bank.
    __shared__ __align__(16) uint16_t sV_T[Fast ? 2 : 1][Fast ? 8 : 128][Fast ? 392 : 24];
    __shared__ __align__(16) uint16_t sP[8][16][24];

    if (tid < 16) {
        s_qpos[tid] = (q0 + tid < M) ? positions[q0 + tid] : -1;
    }
    __syncthreads();

    int32_t q_pos_min = 0x7fffffff;
    int32_t q_pos_max = -1;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int32_t qp = s_qpos[i];
        if (qp >= 0) {
            if (qp < q_pos_min) q_pos_min = qp;
            if (qp > q_pos_max) q_pos_max = qp;
        }
    }
    if (q_pos_max < 0) return;

    const int32_t k_start = (swa_window > 0 && q_pos_min >= swa_window) ? (q_pos_min - swa_window + 1) : 0;
    const int32_t k_end = q_pos_max;
    const int32_t k_full_lo = (swa_window > 0 && q_pos_max >= swa_window) ? (q_pos_max - swa_window + 1) : 0;

    // Load Q[q0..q0+15, qh_local, 0..127] * kScale into per-warp FP16 WMMA A-fragments!
    constexpr float kScale = 0.08838834764831845f; // 1 / sqrt(128)
    halfx8_t q_frag[8];
    const int q_load_m = q0 + lane_i;
    const bool q_load_ok = head_active && (q_load_m < M);
    const float * q_row = q_load_ok
        ? (Q + (static_cast<size_t>(q_load_m) * q_head_count + qh_local) * 128)
        : nullptr;
    #pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
        const int d_off = kt * 16 + lane_h * 8;
        halfx8_t h{};
        if (q_load_ok) {
            const float4 f0 = *reinterpret_cast<const float4 *>(q_row + d_off);
            const float4 f1 = *reinterpret_cast<const float4 *>(q_row + d_off + 4);
            h[0] = static_cast<_Float16>(f0.x * kScale);
            h[1] = static_cast<_Float16>(f0.y * kScale);
            h[2] = static_cast<_Float16>(f0.z * kScale);
            h[3] = static_cast<_Float16>(f0.w * kScale);
            h[4] = static_cast<_Float16>(f1.x * kScale);
            h[5] = static_cast<_Float16>(f1.y * kScale);
            h[6] = static_cast<_Float16>(f1.z * kScale);
            h[7] = static_cast<_Float16>(f1.w * kScale);
        }
        q_frag[kt] = h;
    }

    int32_t my_qpos[8];
    int32_t my_qlo[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int32_t qp = s_qpos[q_base + i];
        my_qpos[i] = qp;
        my_qlo[i] = (swa_window > 0 && qp >= swa_window) ? (qp - swa_window + 1) : 0;
    }

    float m_run[8];
    float l_run[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        m_run[i] = -1e30f;
        l_run[i] = 0.0f;
    }

    floatx8_t o_acc[8];
    #pragma unroll
    for (int dt = 0; dt < 8; ++dt) {
        o_acc[dt] = floatx8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }

    const size_t head_cell = static_cast<size_t>(kvh) * cache_cap;
    const size_t cells = static_cast<size_t>(n_kv_heads) * cache_cap;
    const KvReader<Q8> k_head(k_cache, head_cell, cells);
    const KvReader<Q8> v_head(v_cache, head_cell, cells);
    const bool ring = (swa_window > 0);
    const int ld_t = tid >> 4;        // 0..15
    const int ld_d = (tid & 15) * 8;  // 0, 8, ..., 120

    if constexpr (Fast) {
        typename KvReader<Q8>::Raw next_k{}, next_v{};
        const auto fetch = [&](int32_t kp0) {
            // Rows past the end read the last one and are cleared in put().
            const int32_t kp = min(kp0 + ld_t, k_end), slot = ring ? (kp % cache_cap) : kp;
            next_k = k_head.load(slot, ld_d);
            next_v = v_head.load(slot, ld_d);
        };
        const auto put = [&](int side, int32_t kp0) {
            uint4 k = KvReader<Q8>::fp16(next_k), v = KvReader<Q8>::fp16(next_v);
            if (kp0 + ld_t > k_end) k = v = make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4 *>(&sK[side][ld_t][ld_d]) = k;
            uint16_t vu[8];
            __builtin_memcpy(vu, &v, 16);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sV_T[side][j][ld_d * 3 + ld_t] = vu[j];
        };
        // Sums of the 8 rows of a half wave: this lane has the one of row `mine`.
        const int mine = (lane >> 3 & 1) | (lane >> 1 & 2) | (lane << 1 & 4);
        float l_mine = 0.0f;
        int side = 0;
        fetch(k_start);
        put(side, k_start);
        __syncthreads();
        for (int32_t kp0 = k_start; kp0 <= k_end; kp0 += 16) {
            const bool more = kp0 + 16 <= k_end;
            if (more) fetch(kp0 + 16);
            if (head_active) {
                floatx8_t s_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
                halfx8_t k_frag[8]; // Kept in registers until all products are issued, see below.
                #pragma unroll
                for (int kt = 0; kt < 8; ++kt) __builtin_memcpy(&k_frag[kt], &sK[side][lane_i][kt * 16 + lane_h * 8], 16);
                #pragma unroll
                for (int kt = 0; kt < 8; ++kt) s_acc = mg_wmma_f32_16x16x16_f16(q_frag[kt], k_frag[kt], s_acc);
#if defined(__HIP_DEVICE_COMPILE__)
                #pragma unroll
                for (int kt = 0; kt < 8; ++kt) __asm__ volatile("" : : "v"(k_frag[kt]));
#endif
                const bool unmasked_tile = (kp0 >= k_full_lo) && (kp0 + 15 <= q_pos_min);
                const int32_t kp = kp0 + lane_i;
                float s[8], p[8];
                bool rises = false;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s[i] = s_acc[i];
                    if (!unmasked_tile) {
                        const int32_t qp = my_qpos[i];
                        if (qp < 0 || kp > qp || kp < my_qlo[i] || kp > k_end) s[i] = -1e30f;
                    }
                    rises |= s[i] > m_run[i];
                }
                // Past the first tiles of a long context hardly any row finds a new maximum. Without one the factor of
                // the older sums is exactly 1.
                float alpha_mine = 1.0f;
                if (__ballot(rises)) {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const float m_new = fmaxf(m_run[i], halfwarp_max16(s[i]));
                        const float alpha = __expf(m_run[i] - m_new);
                        m_run[i] = m_new;
                        if (i == mine) alpha_mine = alpha;
                        #pragma unroll
                        for (int dt = 0; dt < 8; ++dt) o_acc[dt][i] *= alpha;
                    }
                }
                halfx8_t ph;
                bool any = false;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    p[i] = (s[i] > -1e29f) ? __expf(s[i] - m_run[i]) : 0.0f;
                    ph[i] = static_cast<_Float16>(p[i]);
                    any |= ph[i] != static_cast<_Float16>(0.0f);
                }
                // The tree of halfwarp_sum16 (lanes 8, 4, 2, 1 apart) for all rows at once: each step hands half of the
                // rows to the other lane.
                #pragma unroll
                for (int n = 4, bit = 8; n; n >>= 1, bit >>= 1)
                    #pragma unroll
                    for (int i = 0; i < n; ++i) {
                        const float even = p[2 * i], odd = p[2 * i + 1];
                        const float keep = (lane & bit) ? odd : even, give = (lane & bit) ? even : odd;
                        p[i] = keep + __shfl_xor(give, bit, 32);
                    }
                l_mine = fmaf(l_mine, alpha_mine, p[0] + __shfl_xor(p[0], 1, 32));

                if (__ballot(any)) { // Weights that are all zero in FP16 add nothing.
                    uint16_t pb[8];
                    __builtin_memcpy(pb, &ph, 16);
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) sP[wid][q_base + i][lane_i] = pb[i];
                    halfx8_t p_frag, v_frag[8]; // Only this wave uses its part of sP.
                    __builtin_memcpy(&p_frag, &sP[wid][lane_i][lane_h * 8], 16);
                    #pragma unroll
                    for (int dt = 0; dt < 8; ++dt) __builtin_memcpy(&v_frag[dt], &sV_T[side][lane_i & 7][(dt * 2 + (lane_i >> 3)) * 24 + lane_h * 8], 16);
                    #pragma unroll
                    for (int dt = 0; dt < 8; ++dt) o_acc[dt] = mg_wmma_f32_16x16x16_f16(p_frag, v_frag[dt], o_acc[dt]);
#if defined(__HIP_DEVICE_COMPILE__)
                    __asm__ volatile("" : : "v"(p_frag));
                    #pragma unroll
                    for (int dt = 0; dt < 8; ++dt) __asm__ volatile("" : : "v"(v_frag[dt]));
#endif
                }
            }
            if (more) {
                side ^= 1; // Every wave is done with this side since the last barrier.
                put(side, kp0 + 16);
                __syncthreads();
            }
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) l_run[i] = __shfl(l_mine, lane_h * 16 + ((i & 1) << 3 | (i & 2) << 1 | (i & 4) >> 1), 32);
    } else for (int32_t kp0 = k_start; kp0 <= k_end; kp0 += 16) {
        const int32_t t_cnt = min(16, k_end - kp0 + 1);
        if (ld_t < t_cnt) {
            const int32_t kp = kp0 + ld_t;
            const int32_t slot = ring ? (kp % cache_cap) : kp;
            *reinterpret_cast<uint4 *>(&sK[0][ld_t][ld_d]) = KvReader<Q8>::fp16(k_head.load(slot, ld_d));
            const uint4 v8 = KvReader<Q8>::fp16(v_head.load(slot, ld_d));
            uint16_t vu[8];
            __builtin_memcpy(vu, &v8, 16);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sV_T[0][ld_d + j][ld_t] = vu[j];
        } else {
            *reinterpret_cast<uint4 *>(&sK[0][ld_t][ld_d]) = make_uint4(0, 0, 0, 0);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sV_T[0][ld_d + j][ld_t] = 0;
        }
        __syncthreads();

        if (head_active) {
            // 1. S = Q[16, 128] @ K^T[128, 16] via 8 WMMA 16x16x16 FP16->FP32 ops
            floatx8_t s_acc = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            // Every K fragment keeps its own registers until all products are issued. When the compiler reloads the
            // source registers of a WMMA that was just issued, the Q8 build returns wrong scores for single waves in
            // about 1 of 2000 launches on gfx1201.
            halfx8_t k_frag[8];
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) __builtin_memcpy(&k_frag[kt], &sK[0][lane_i][kt * 16 + lane_h * 8], 16);
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) s_acc = mg_wmma_f32_16x16x16_f16(q_frag[kt], k_frag[kt], s_acc);
#if defined(__HIP_DEVICE_COMPILE__)
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) __asm__ volatile("" : : "v"(k_frag[kt]));
#endif

            // 2. Online softmax across 16 K-columns (pure 16-lane half-warp shuffle, zero LDS!)
            const bool unmasked_tile = (kp0 >= k_full_lo) && (kp0 + 15 <= q_pos_min);
            const int32_t kp = kp0 + lane_i;

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float s = s_acc[i];
                if (!unmasked_tile) {
                    const int32_t qp = my_qpos[i];
                    if (qp < 0 || kp > qp || kp < my_qlo[i] || kp > k_end) s = -1e30f;
                }
                const float m_tile = halfwarp_max16(s);
                const float m_new = fmaxf(m_run[i], m_tile);
                const float alpha = __expf(m_run[i] - m_new);
                const float p = (s > -1e29f) ? __expf(s - m_new) : 0.0f;
                const float l_tile = halfwarp_sum16(p);
                l_run[i] = fmaf(l_run[i], alpha, l_tile);
                m_run[i] = m_new;

                if (alpha != 1.0f) {
                    #pragma unroll
                    for (int dt = 0; dt < 8; ++dt) o_acc[dt][i] *= alpha;
                }

                const _Float16 ph = static_cast<_Float16>(p);
                uint16_t pb;
                __builtin_memcpy(&pb, &ph, 2);
                sP[wid][q_base + i][lane_i] = pb;
            }
        }
        __syncthreads();

        if (head_active) {
            // 3. O += P[16, 16] @ V[16, 128] via 8 WMMA 16x16x16 FP16->FP32 ops
            halfx8_t p_frag;
            __builtin_memcpy(&p_frag, &sP[wid][lane_i][lane_h * 8], 16);
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                halfx8_t v_frag;
                __builtin_memcpy(&v_frag, &sV_T[0][dt * 16 + lane_i][lane_h * 8], 16);
                o_acc[dt] = mg_wmma_f32_16x16x16_f16(p_frag, v_frag, o_acc[dt]);
            }
        }
        __syncthreads();
    }

    if constexpr (OUT8) {
        // 4'. Normalize, fuse sigmoid(gate), and store FP8 tiles: warps 2j and 2j + 1 hold the two heads of one 256-wide
        // block (heads come in even pairs), so a row's block amax is the max of both warps' row maxima. Every warp
        // reaches the barrier (inactive heads write nothing).
        __shared__ float s_amax[8][16];
        float rmax[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gm = q0 + q_base + i;
            const bool ok = head_active && gm < M;
            const float inv_l = (l_run[i] > 0.0f) ? (1.0f / l_run[i]) : 0.0f;
            const size_t row_off = (static_cast<size_t>(ok ? gm : 0) * q_head_count + qh_local) * 128;
            float a = 0.0f;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const int d = dt * 16 + lane_i;
                float v = 0.0f;
                if (ok) v = o_acc[dt][i] * inv_l * (1.0f / (1.0f + __expf(-gate[row_off + d])));
                o_acc[dt][i] = v;
                a = fmaxf(a, fabsf(v));
            }
            rmax[i] = halfwarp_max16(a);
        }
        if (lane_i == 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) s_amax[wid][q_base + i] = rmax[i];
        }
        __syncthreads();
        if (!head_active) return;
        const int kb_per_row = q_head_count >> 1;
        const int kb = qh_local >> 1;
        const int col0 = (qh_local & 1) * 128;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int gm = q0 + q_base + i;
            if (gm >= M) continue;
            const float a = fmaxf(s_amax[wid][q_base + i], s_amax[wid ^ 1][q_base + i]);
            const float isc = fp8_inv_scale(a);
            Fp8Tile256 & t = out_fp8[static_cast<size_t>(gm >> 7) * kb_per_row + kb];
            const int r = gm & 127;
            #pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                const int c = col0 + dt * 16 + lane_i;
                t.q[c >> 6][r][c & 63] = static_cast<uint8_t>(fp8_pack_lo(o_acc[dt][i] * isc, 0.0f) & 0xFFu);
            }
            if (lane_i == 0 && (qh_local & 1) == 0) t.sc[r] = fp8_scale(a);
        }
        return;
    }
    if (!head_active) return;

    // 4. Normalize by 1/l_run, fuse sigmoid(gate), and store FP16 output!
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int gm = q0 + q_base + i;
        if (gm >= M) continue;
        const float inv_l = (l_run[i] > 0.0f) ? (1.0f / l_run[i]) : 0.0f;
        const size_t row_off = (static_cast<size_t>(gm) * q_head_count + qh_local) * 128;
        #pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const int d = dt * 16 + lane_i;
            const float g = 1.0f / (1.0f + __expf(-gate[row_off + d]));
            out_f16[row_off + d] = fp32_to_fp16(o_acc[dt][i] * inv_l * g);
        }
    }
}

void launch_flash_prefill_d128_gated_f16(
    hipStream_t stream,
    const float * Q,
    const float * gate,
    const void * k_cache,
    const void * v_cache,
    bool kv_q8,
    const int32_t * positions_dev,
    uint16_t * out_f16,
    int32_t M,
    int32_t q_head_start,
    int32_t q_head_count,
    int32_t total_q_heads,
    int32_t n_kv_heads,
    int32_t cache_cap,
    int32_t swa_window,
    Fp8Tile256 * out_fp8) {
    if (M <= 0) return;
    const int32_t gqa_ratio = total_q_heads / n_kv_heads;
    const int32_t n_qh_groups = (gqa_ratio + 7) / 8;
    const dim3 grid(n_kv_heads * n_qh_groups, (M + 15) / 16);
    const auto launch = [&](auto fmt) {
        static const bool plain = [] {
            const char * v = std::getenv("MOFU_MUSE_PREFILL_FAST"); // 0: the plain tile loop, for comparisons
            return v && v[0] == '0';
        }();
        if (out_fp8) {
            if (plain)
                k_flash_prefill_d128_wmma_gated_f16<decltype(fmt)::value, false, true><<<grid, dim3(256), 0, stream>>>(
                    Q, gate, k_cache, v_cache, positions_dev, nullptr, out_fp8,
                    M, q_head_start, q_head_count, gqa_ratio, n_kv_heads, n_qh_groups, cache_cap, swa_window);
            else
                k_flash_prefill_d128_wmma_gated_f16<decltype(fmt)::value, true, true><<<grid, dim3(256), 0, stream>>>(
                    Q, gate, k_cache, v_cache, positions_dev, nullptr, out_fp8,
                    M, q_head_start, q_head_count, gqa_ratio, n_kv_heads, n_qh_groups, cache_cap, swa_window);
        } else if (plain)
            k_flash_prefill_d128_wmma_gated_f16<decltype(fmt)::value, false, false><<<grid, dim3(256), 0, stream>>>(
                Q, gate, k_cache, v_cache, positions_dev, out_f16, nullptr,
                M, q_head_start, q_head_count, gqa_ratio, n_kv_heads, n_qh_groups, cache_cap, swa_window);
        else
            k_flash_prefill_d128_wmma_gated_f16<decltype(fmt)::value, true, false><<<grid, dim3(256), 0, stream>>>(
                Q, gate, k_cache, v_cache, positions_dev, out_f16, nullptr,
                M, q_head_start, q_head_count, gqa_ratio, n_kv_heads, n_qh_groups, cache_cap, swa_window);
    };
    if (kv_q8) launch(std::true_type{});
    else launch(std::false_type{});
}

// ---- 5. Fused post_norm(eps=1e-8) + residual add + next_pre_norm(eps=1e-5) -> Q8_1/F16 ----
__global__ __launch_bounds__(256) void k_post_norm_add_pre_norm_mg(
    float * __restrict__ x,
    const float * __restrict__ proj,
    const float * __restrict__ post_w,
    const float * __restrict__ next_pre_w,
    block_q8_1 * __restrict__ next_q8_out,
    uint16_t * __restrict__ next_f16_out,
    int32_t dim,
    float post_eps,
    float pre_eps,
    Fp8Tile256 * __restrict__ next_fp8_out,
    int32_t fp8_row0) {
    __shared__ float s_warp[8];
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    float * xrow = x + static_cast<size_t>(m) * dim;
    const float * prow = proj + static_cast<size_t>(m) * dim;

    float ss0 = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float v = prow[i];
        ss0 += v * v;
    }
    ss0 = warp_sum32(ss0);
    if (lane == 0) s_warp[wid] = ss0;
    __syncthreads();
    if (wid == 0) {
        float sum = (lane < 8) ? s_warp[lane] : 0.0f;
        sum = warp_sum32(sum);
        if (lane == 0) s_warp[0] = rsqrtf(sum / static_cast<float>(dim) + post_eps);
    }
    __syncthreads();
    const float inv_post = s_warp[0];

    float ss1 = 0.0f;
    for (int i = tid; i < dim; i += 256) {
        const float nv = xrow[i] + prow[i] * inv_post * post_w[i];
        xrow[i] = nv;
        ss1 += nv * nv;
    }
    if (!next_pre_w) return;

    ss1 = warp_sum32(ss1);
    __syncthreads(); // ensure every wave has read inv_post from s_warp[0] before reusing s_warp
    if (lane == 0) s_warp[wid] = ss1;
    __syncthreads();
    if (wid == 0) {
        float sum = (lane < 8) ? s_warp[lane] : 0.0f;
        sum = warp_sum32(sum);
        if (lane == 0) s_warp[0] = rsqrtf(sum / static_cast<float>(dim) + pre_eps);
    }
    __syncthreads();
    const float inv_pre = s_warp[0];

    if (next_fp8_out) {
        const int nb = dim >> 8;
        for (int b = wid; b < nb; b += 8) {
            const int base = b * 256 + lane * 8;
            float v[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = xrow[base + j] * inv_pre * next_pre_w[base + j];
            store_fp8_block256(next_fp8_out, nb, fp8_row0 + m, b, lane, v);
        }
    }
    const int n_blocks32 = dim >> 5;
    block_q8_1 * qrow = next_q8_out ? (next_q8_out + static_cast<size_t>(m) * n_blocks32) : nullptr;
    uint16_t * frow = next_f16_out ? (next_f16_out + static_cast<size_t>(m) * dim) : nullptr;
    for (int b32 = wid; b32 < n_blocks32; b32 += 8) {
        const int idx = b32 * 32 + lane;
        const float y = xrow[idx] * inv_pre * next_pre_w[idx];
        if (frow) frow[idx] = fp32_to_fp16(y);
        if (qrow) {
            const float amax = warp_max32(fabsf(y));
            const float d = amax / 127.0f;
            const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int q = __float2int_rn(y * inv_d);
            q = max(-127, min(127, q));
            const int32_t sum_q = warp_sum32_i32(q);
            qrow[b32].qs[lane] = static_cast<int8_t>(q);
            if (lane == 0) {
                qrow[b32].d = d;
                qrow[b32].s = d * static_cast<float>(sum_q);
                qrow[b32].pad[0] = 0;
                qrow[b32].pad[1] = 0;
            }
        }
    }
}

void launch_post_norm_add_pre_norm_mg(
    hipStream_t stream,
    float * x,
    const float * proj,
    const float * post_w,
    const float * next_pre_w,
    block_q8_1 * next_q8_out,
    uint16_t * next_f16_out,
    int32_t M,
    int32_t dim,
    float post_eps,
    float pre_eps,
    Fp8Tile256 * next_fp8_out,
    int32_t fp8_row0) {
    if (M <= 0) return;
    k_post_norm_add_pre_norm_mg<<<dim3(M), dim3(256), 0, stream>>>(
        x, proj, post_w, next_pre_w, next_q8_out, next_f16_out, dim, post_eps, pre_eps, next_fp8_out, fp8_row0);
}

// Per-superblock-pair contribution with a fixed FP32 order (-ffast-math may otherwise reassociate the M=1 and
// M=2..4 instantiations differently, and one ulp in an FFN activation can flip the next Q8 code).
__device__ __forceinline__ float q4k_pair_accumulate(float acc, float d1, float xd0, int dot0, float dm1, float xs0,
                                                     float d2, float xd1, int dot1, float dm2, float xs1) {
#pragma clang fp reassociate(off)
    return acc + ((d1 * xd0 * static_cast<float>(dot0) - dm1 * xs0) + (d2 * xd1 * static_cast<float>(dot1) - dm2 * xs1));
}

// ---- 6. Fused FFN Gate + Up Q4_K sdot4 GEMV + SiLU(gate) * up + Q8_1 quant (M = 1..16 token rows) ----
// Each weight block is loaded once and applied to all MR activation rows (verify reads the FFN weights once
// instead of MR times). Per row, the accumulation order and expressions are exactly the M=1 decode kernel's.
//
// Block = 8 waves x 4 output rows = 32 rows (one Q8_1 output block per activation row). RPW = rows a wave streams
// CONCURRENTLY: RPW = 1 is the original row-serial loop (one row's 26 Q4_K blocks = 4 dependent load rounds, the
// last only 2/8 lane groups busy, then a reduction before the next row's loads may issue); RPW = 2 / 4 interleave
// 2 / 4 rows inside the same ib loop, so every round keeps 2x / 4x the weight bytes in flight and one activation
// load feeds 2*RPW weight rows. Each (row, lane) accumulator still sees its blocks in the same ib order through the
// same q4k_pair_accumulate, and the reductions / SiLU / quantization are unchanged: bitwise identical for any RPW.
// MR > 8 (DFlash-2 blocks of 9..16 rows) passes the real row count in M (rows >= M are skipped).
template <int MR, int RPW>
__global__ __launch_bounds__(256) void k_gemv_gate_up_swiglu_q4_K(
    const block_q4_K * __restrict__ W_gate,
    const block_q4_K * __restrict__ W_up,
    const block_q8_1 * __restrict__ X,
    block_q8_1 * __restrict__ q8_out,
    int32_t N,
    int32_t K,
    int32_t M) {
    static_assert(RPW == 1 || RPW == 2 || RPW == 4, "RPW must divide the 4 rows of a wave");
    __shared__ float s_val[MR][32];
    const int wid = threadIdx.x >> 5;  // 0..7
    const int lane = threadIdx.x & 31;
    const int bidx = blockIdx.x;
    const int n0 = bidx * 32;
    if (n0 >= N) return;
    const int rows = (MR > 8) ? M : MR;

    const int nb_k = K >> 8;
    const int nb_x = K >> 5;
    const int blk_in_wave = lane >> 2; // 0..7
    const int chunk = lane & 3;        // 0..3
    const int row0 = n0 + wid * 4;

    #pragma nounroll
    for (int r0 = 0; r0 < 4; r0 += RPW) {
        float acc_g[RPW][MR], acc_u[RPW][MR];
        #pragma unroll
        for (int j = 0; j < RPW; ++j) {
            #pragma unroll
            for (int m = 0; m < MR; ++m) { acc_g[j][m] = 0.0f; acc_u[j][m] = 0.0f; }
        }

        for (int ib = blk_in_wave; ib < nb_k; ib += 8) {
            const int xb0 = ib * 8 + chunk * 2 + 0;
            const int xb1 = ib * 8 + chunk * 2 + 1;

            float dg1[RPW], dmg1[RPW], dg2[RPW], dmg2[RPW], du1[RPW], dmu1[RPW], du2[RPW], dmu2[RPW];
            uint32_t wg8[RPW][8], wu8[RPW][8];
            #pragma unroll
            for (int j = 0; j < RPW; ++j) {
                const block_q4_K & bg = W_gate[static_cast<size_t>(row0 + r0 + j) * nb_k + ib];
                const block_q4_K & bu = W_up[static_cast<size_t>(row0 + r0 + j) * nb_k + ib];
                const uint4 vg0 = load_u128_unaligned(bg.qs + chunk * 32 + 0);
                const uint4 vg1 = load_u128_unaligned(bg.qs + chunk * 32 + 16);
                const uint4 vu0 = load_u128_unaligned(bu.qs + chunk * 32 + 0);
                const uint4 vu1 = load_u128_unaligned(bu.qs + chunk * 32 + 16);
                wg8[j][0] = vg0.x; wg8[j][1] = vg0.y; wg8[j][2] = vg0.z; wg8[j][3] = vg0.w;
                wg8[j][4] = vg1.x; wg8[j][5] = vg1.y; wg8[j][6] = vg1.z; wg8[j][7] = vg1.w;
                wu8[j][0] = vu0.x; wu8[j][1] = vu0.y; wu8[j][2] = vu0.z; wu8[j][3] = vu0.w;
                wu8[j][4] = vu1.x; wu8[j][5] = vu1.y; wu8[j][6] = vu1.z; wu8[j][7] = vu1.w;

                const float dg = fp16_to_fp32(bg.d);
                const float dming = fp16_to_fp32(bg.dmin);
                uint8_t sc0g, m0g, sc1g, m1g;
                get_scale_min_k4(chunk * 2 + 0, bg.scales, sc0g, m0g);
                get_scale_min_k4(chunk * 2 + 1, bg.scales, sc1g, m1g);
                dg1[j] = dg * static_cast<float>(sc0g); dmg1[j] = dming * static_cast<float>(m0g);
                dg2[j] = dg * static_cast<float>(sc1g); dmg2[j] = dming * static_cast<float>(m1g);

                const float du = fp16_to_fp32(bu.d);
                const float dminu = fp16_to_fp32(bu.dmin);
                uint8_t sc0u, m0u, sc1u, m1u;
                get_scale_min_k4(chunk * 2 + 0, bu.scales, sc0u, m0u);
                get_scale_min_k4(chunk * 2 + 1, bu.scales, sc1u, m1u);
                du1[j] = du * static_cast<float>(sc0u); dmu1[j] = dminu * static_cast<float>(m0u);
                du2[j] = du * static_cast<float>(sc1u); dmu2[j] = dminu * static_cast<float>(m1u);
            }

            #pragma unroll
            for (int m = 0; m < MR; ++m) {
                if (MR > 8 && m >= rows) continue;   // predicated (uniform), the loop stays fully unrolled
                const block_q8_1 & x0 = X[static_cast<size_t>(m) * nb_x + xb0];
                const block_q8_1 & x1 = X[static_cast<size_t>(m) * nb_x + xb1];
                const uint4 a0 = load_u128_unaligned(x0.qs + 0);
                const uint4 b0 = load_u128_unaligned(x0.qs + 16);
                const uint4 a1 = load_u128_unaligned(x1.qs + 0);
                const uint4 b1 = load_u128_unaligned(x1.qs + 16);
                const int32_t x0a[8] = {static_cast<int32_t>(a0.x), static_cast<int32_t>(a0.y),
                                        static_cast<int32_t>(a0.z), static_cast<int32_t>(a0.w),
                                        static_cast<int32_t>(b0.x), static_cast<int32_t>(b0.y),
                                        static_cast<int32_t>(b0.z), static_cast<int32_t>(b0.w)};
                const int32_t x1a[8] = {static_cast<int32_t>(a1.x), static_cast<int32_t>(a1.y),
                                        static_cast<int32_t>(a1.z), static_cast<int32_t>(a1.w),
                                        static_cast<int32_t>(b1.x), static_cast<int32_t>(b1.y),
                                        static_cast<int32_t>(b1.z), static_cast<int32_t>(b1.w)};
                const float x0d = x0.d, x0s = x0.s, x1d = x1.d, x1s = x1.s;

                #pragma unroll
                for (int j = 0; j < RPW; ++j) {
                    int dg_0 = 0, dg_1 = 0, du_0 = 0, du_1 = 0;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const uint32_t g4 = wg8[j][k];
                        const uint32_t u4 = wu8[j][k];
                        dg_0 = sdot4_i32(static_cast<int32_t>(g4 & 0x0F0F0F0Fu), x0a[k], dg_0);
                        dg_1 = sdot4_i32(static_cast<int32_t>((g4 >> 4) & 0x0F0F0F0Fu), x1a[k], dg_1);
                        du_0 = sdot4_i32(static_cast<int32_t>(u4 & 0x0F0F0F0Fu), x0a[k], du_0);
                        du_1 = sdot4_i32(static_cast<int32_t>((u4 >> 4) & 0x0F0F0F0Fu), x1a[k], du_1);
                    }
                    acc_g[j][m] = q4k_pair_accumulate(acc_g[j][m], dg1[j], x0d, dg_0, dmg1[j], x0s, dg2[j], x1d, dg_1, dmg2[j], x1s);
                    acc_u[j][m] = q4k_pair_accumulate(acc_u[j][m], du1[j], x0d, du_0, dmu1[j], x0s, du2[j], x1d, du_1, dmu2[j], x1s);
                }
            }
        }

        #pragma unroll
        for (int j = 0; j < RPW; ++j) {
            #pragma unroll
            for (int m = 0; m < MR; ++m) {
                if (MR > 8 && m >= rows) continue;
                const float g = warp_sum32(acc_g[j][m]);
                const float u = warp_sum32(acc_u[j][m]);
                if (lane == 0) {
                    const float silu_g = g / (1.0f + __expf(-g));
                    s_val[m][wid * 4 + r0 + j] = silu_g * u;
                }
            }
        }
    }
    __syncthreads();

    // Warp m quantizes row m's 32 outputs into one Q8_1 block (rows > 8: warps take rows m, m + 8).
    for (int m = wid; m < rows; m += 8) {
        const float y = s_val[m][lane];
        const float amax = warp_max32(fabsf(y));
        const float d = amax / 127.0f;
        const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(y * inv_d);
        q = max(-127, min(127, q));
        const int32_t sum_q = warp_sum32_i32(q);
        block_q8_1 & dst = q8_out[static_cast<size_t>(m) * (N >> 5) + bidx];
        dst.qs[lane] = static_cast<int8_t>(q);
        if (lane == 0) {
            dst.d = d;
            dst.s = d * static_cast<float>(sum_q);
            dst.pad[0] = 0;
            dst.pad[1] = 0;
        }
    }
}

// MOFU_MUSE_GATEUP_RPW=1|2|4 forces the rows a wave streams concurrently (1 = the original row-serial kernel);
// unset = per-M default below. All values are bitwise identical.
static int gate_up_rpw_env() {
    static const int v = [] {
        const char * e = std::getenv("MOFU_MUSE_GATEUP_RPW");
        const int x = (e && *e) ? std::atoi(e) : 0;
        return (x == 1 || x == 2 || x == 4) ? x : 0;
    }();
    return v;
}

// gfx1201 resource usage (hipcc -O3): RPW 1 / 2 / 4 = 80 / 90 / 135 VGPRs at M = 1 (occupancy 16 / 16 / 10),
// 113 / 189 / 256+spill at M = 8. RPW = 4 is only built for M <= 2 (it spills above). Default 2: twice the
// weight bytes in flight per wave and half the activation loads per weight byte at no M=1 occupancy cost.
int gate_up_rows_per_wave(int32_t M) {
    if (M > 8) return 1;   // 16-row accumulators leave no room for a second row
    int e = gate_up_rpw_env();
    if (e == 4 && M > 2) e = 2;
    // 8 input rows put extra pressure on the register file. The 1-row
    // specialization wins here on gfx1200/1201, but loses at M=5..7.
    return e ? e : (M == 8 ? 1 : 2);
}

template <int MR>
static void launch_gate_up_mr(hipStream_t stream, int rpw, dim3 grid, const block_q4_K * wg, const block_q4_K * wu,
                              const block_q8_1 * X, block_q8_1 * out, int32_t N, int32_t K, int32_t M) {
    const dim3 block(256);
    if constexpr (MR <= 2) {
        if (rpw == 4) { k_gemv_gate_up_swiglu_q4_K<MR, 4><<<grid, block, 0, stream>>>(wg, wu, X, out, N, K, M); return; }
    }
    if constexpr (MR <= 8) {
        if (rpw >= 2) { k_gemv_gate_up_swiglu_q4_K<MR, 2><<<grid, block, 0, stream>>>(wg, wu, X, out, N, K, M); return; }
    }
    k_gemv_gate_up_swiglu_q4_K<MR, 1><<<grid, block, 0, stream>>>(wg, wu, X, out, N, K, M);
}

void launch_gemv_gate_up_swiglu_q8_1_q4k(
    hipStream_t stream,
    const void * W_gate_q4k,
    const void * W_up_q4k,
    const block_q8_1 * X_q8,
    block_q8_1 * q8_out,
    int32_t N,
    int32_t K,
    int32_t M) {
    if (N <= 0 || K <= 0 || M <= 0 || M > kMaxGateUpRows) return;
    const auto * wg = static_cast<const block_q4_K *>(W_gate_q4k);
    const auto * wu = static_cast<const block_q4_K *>(W_up_q4k);
    const dim3 grid(N / 32);
    const int rpw = gate_up_rows_per_wave(M);
    switch (M) {
        case 1: launch_gate_up_mr<1>(stream, rpw, grid, wg, wu, X_q8, q8_out, N, K, M); break;
        case 2: launch_gate_up_mr<2>(stream, rpw, grid, wg, wu, X_q8, q8_out, N, K, M); break;
        case 3: launch_gate_up_mr<3>(stream, rpw, grid, wg, wu, X_q8, q8_out, N, K, M); break;
        case 4: launch_gate_up_mr<4>(stream, rpw, grid, wg, wu, X_q8, q8_out, N, K, M); break;
        case 5: launch_gate_up_mr<5>(stream, rpw, grid, wg, wu, X_q8, q8_out, N, K, M); break;
        case 6: launch_gate_up_mr<6>(stream, rpw, grid, wg, wu, X_q8, q8_out, N, K, M); break;
        case 7: launch_gate_up_mr<7>(stream, rpw, grid, wg, wu, X_q8, q8_out, N, K, M); break;
        case 8: launch_gate_up_mr<8>(stream, rpw, grid, wg, wu, X_q8, q8_out, N, K, M); break;
        default: launch_gate_up_mr<16>(stream, rpw, grid, wg, wu, X_q8, q8_out, N, K, M); break;
    }
}

__global__ __launch_bounds__(256) void k_swiglu_f16(
    const float * __restrict__ gate,
    const float * __restrict__ up,
    uint16_t * __restrict__ f16_out,
    int64_t n_elems) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n_elems) return;
    const float g = gate[i];
    const float y = (g / (1.0f + __expf(-g))) * up[i];
    f16_out[i] = fp32_to_fp16(y);
}

void launch_swiglu_f16(
    hipStream_t stream,
    const float * gate,
    const float * up,
    uint16_t * f16_out,
    int64_t n_elems) {
    if (n_elems <= 0) return;
    const int64_t blocks = (n_elems + 255) / 256;
    k_swiglu_f16<<<dim3(static_cast<unsigned>(blocks)), dim3(256), 0, stream>>>(gate, up, f16_out, n_elems);
}

// ---- 7. Scale + Tanh Softcap + Argmax + Nonfinite guard -> packed SingleTransferDecodeOut ----
__global__ __launch_bounds__(256) void k_scale_softcap_argmax_stage1(
    float * __restrict__ logits,
    int32_t n_vocab,
    int32_t vocab_offset,
    float logit_scale,
    float softcap,
    ArgmaxScratch * __restrict__ scratch) {
    __shared__ float s_val[8];
    __shared__ int32_t s_id[8];
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int stride = gridDim.x * 256;
    float * row = logits + static_cast<size_t>(m) * n_vocab;
    ArgmaxScratch & sc = scratch[m];

    float best_v = -1e38f;
    int32_t best_i = -1;
    int32_t bad = 0;
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;

    for (int i = blockIdx.x * 256 + tid; i < n_vocab; i += stride) {
        float v = row[i] * logit_scale;
        if (softcap > 0.0f) v = softcap * tanhf(v * inv_cap);
        row[i] = v;
        if (!(v == v) || fabsf(v) > 1e35f) {
            bad = 1;
        } else if (v > best_v || (v == best_v && (best_i < 0 || (vocab_offset + i) < best_i))) {
            best_v = v;
            best_i = vocab_offset + i;
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const int32_t oi = __shfl_xor(best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi >= 0 && (best_i < 0 || oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) {
        s_val[wid] = best_v;
        s_id[wid] = best_i;
    }
    // Block-wide OR of the nonfinite flag doubles as the barrier for s_val / s_id (no memset, no atomics).
    const int any_bad = __syncthreads_or(bad);
    if (wid == 0) {
        float v = (lane < 8) ? s_val[lane] : -1e38f;
        int32_t id = (lane < 8) ? s_id[lane] : -1;
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor(v, off, 32);
            const int32_t oi = __shfl_xor(id, off, 32);
            if (ov > v || (ov == v && oi >= 0 && (id < 0 || oi < id))) {
                v = ov;
                id = oi;
            }
        }
        if (lane == 0) {
            sc.val[blockIdx.x] = v;
            sc.id[blockIdx.x] = id;
            sc.bad[blockIdx.x] = any_bad ? 1 : 0;
        }
    }
}

__global__ __launch_bounds__(256) void k_argmax_final_packed(
    const ArgmaxScratch * __restrict__ scratch,
    int32_t n_blocks,
    rdna4::runtime::SingleTransferDecodeOut * __restrict__ out) {
    __shared__ float s_val[8];
    __shared__ int32_t s_id[8];
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const ArgmaxScratch & sc = scratch[m];

    float best_v = -1e38f;
    int32_t best_i = -1;
    int32_t bad = 0;
    for (int i = tid; i < n_blocks; i += 256) {
        const float v = sc.val[i];
        const int32_t id = sc.id[i];
        bad |= sc.bad[i];
        if (v > best_v || (v == best_v && id >= 0 && (best_i < 0 || id < best_i))) {
            best_v = v;
            best_i = id;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor(best_v, off, 32);
        const int32_t oi = __shfl_xor(best_i, off, 32);
        if (ov > best_v || (ov == best_v && oi >= 0 && (best_i < 0 || oi < best_i))) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) { s_val[wid] = best_v; s_id[wid] = best_i; }
    const int any_bad = __syncthreads_or(bad);
    if (wid == 0) {
        float v = (lane < 8) ? s_val[lane] : -1e38f;
        int32_t id = (lane < 8) ? s_id[lane] : -1;
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor(v, off, 32);
            const int32_t oi = __shfl_xor(id, off, 32);
            if (ov > v || (ov == v && oi >= 0 && (id < 0 || oi < id))) {
                v = ov;
                id = oi;
            }
        }
        if (lane == 0) {
            out[m].argmax_id = id;
            out[m].argmax_val = v;
            out[m].nonfinite = any_bad ? 1 : 0;
        }
    }
}

void launch_scale_softcap_argmax_rows(
    hipStream_t stream,
    float * logits,
    int32_t n_vocab,
    int32_t vocab_offset,
    float logit_scale,
    float softcap,
    ArgmaxScratch * scratch,
    rdna4::runtime::SingleTransferDecodeOut * out,
    int32_t M) {
    if (M <= 0) return;
    k_scale_softcap_argmax_stage1<<<dim3(ArgmaxScratch::kBlocks, M), dim3(256), 0, stream>>>(
        logits, n_vocab, vocab_offset, logit_scale, softcap, scratch);
    k_argmax_final_packed<<<dim3(1, M), dim3(256), 0, stream>>>(
        scratch, ArgmaxScratch::kBlocks, out);
}

void launch_scale_softcap_argmax(
    hipStream_t stream,
    float * logits,
    int32_t n_vocab,
    int32_t vocab_offset,
    float logit_scale,
    float softcap,
    ArgmaxScratch * scratch,
    rdna4::runtime::SingleTransferDecodeOut * out) {
    launch_scale_softcap_argmax_rows(stream, logits, n_vocab, vocab_offset, logit_scale, softcap, scratch, out, 1);
}

// ---- 8. Prefill Q4_K x FP16-X WMMA GEMM variants (mainloop mirrors g4::k_gemm_wmma_q4_K_f16x exactly) ----
//   MULTI   : up to 4 independent (W, Y, N) segments sharing X in ONE launch (Q|K|V|attn-gate).
//             Tiles are 128x128 per segment, so every output is bitwise identical to separate GEMMs.
//   GATE_UP : each block computes a 128(M) x 64(N) tile of BOTH ffn_gate and ffn_up from the same LDS
//             X tile; every warp holds gate and up accumulators for the SAME 16 columns, so SiLU(g)*u is
//             applied in registers and written as FP16 (no FP32 [M, ff] gate/up round-trip, no SwiGLU pass).
using halfx8_t  = __attribute__((ext_vector_type(8))) _Float16;
using floatx8_t = __attribute__((ext_vector_type(8))) float;

__device__ __forceinline__ floatx8_t wmma_f32_16x16x16_f16_mg(halfx8_t a, halfx8_t b, floatx8_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    (void)a; (void)b;
    return c;
#endif
}

__device__ __forceinline__ halfx8_t load_f16x8_lds_mg(const _Float16 * p) {
    halfx8_t v;
    __builtin_memcpy(&v, p, 16);
    return v;
}

__device__ __forceinline__ halfx8_t q4k_lo_u8x8_to_f16_mg(uint32_t w0, uint32_t w1, _Float16 d, _Float16 m) {
    uint32_t h[4];
    h[0] = (w0 & 0x000Fu)         | ((w0 & 0x0F00u) << 8)   | 0x64006400u;
    h[1] = ((w0 >> 16) & 0x000Fu) | ((w0 >> 8) & 0x0F0000u) | 0x64006400u;
    h[2] = (w1 & 0x000Fu)         | ((w1 & 0x0F00u) << 8)   | 0x64006400u;
    h[3] = ((w1 >> 16) & 0x000Fu) | ((w1 >> 8) & 0x0F0000u) | 0x64006400u;
    halfx8_t v;
    __builtin_memcpy(&v, h, 16);
    const _Float16 b = (_Float16)1024.0f;
    const halfx8_t bias = {b, b, b, b, b, b, b, b};
    const halfx8_t dv   = {d, d, d, d, d, d, d, d};
    const halfx8_t mv   = {m, m, m, m, m, m, m, m};
    return (v - bias) * dv - mv;
}

__device__ __forceinline__ halfx8_t q4k_hi_u8x8_to_f16_mg(uint32_t w0, uint32_t w1, _Float16 d, _Float16 m) {
    uint32_t h[4];
    h[0] = ((w0 >> 4)  & 0x000Fu) | ((w0 << 4)  & 0x0F0000u) | 0x64006400u;
    h[1] = ((w0 >> 20) & 0x000Fu) | ((w0 >> 12) & 0x0F0000u) | 0x64006400u;
    h[2] = ((w1 >> 4)  & 0x000Fu) | ((w1 << 4)  & 0x0F0000u) | 0x64006400u;
    h[3] = ((w1 >> 20) & 0x000Fu) | ((w1 >> 12) & 0x0F0000u) | 0x64006400u;
    halfx8_t v;
    __builtin_memcpy(&v, h, 16);
    const _Float16 b = (_Float16)1024.0f;
    const halfx8_t bias = {b, b, b, b, b, b, b, b};
    const halfx8_t dv   = {d, d, d, d, d, d, d, d};
    const halfx8_t mv   = {m, m, m, m, m, m, m, m};
    return (v - bias) * dv - mv;
}

__device__ __forceinline__ void decode_q4k_pair_scales_mg(
    const uint4 & hdr, int p, _Float16 & d0h, _Float16 & m0h, _Float16 & d1h, _Float16 & m1h) {
    const float dw   = fp16_to_fp32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
    const float dmin = fp16_to_fp32(static_cast<uint16_t>(hdr.x >> 16));
    uint32_t sc0, mm0, sc1, mm1;
    if (p < 2) {
        const int sh0 = p * 16;
        const int sh1 = sh0 + 8;
        sc0 = (hdr.y >> sh0) & 63u;
        sc1 = (hdr.y >> sh1) & 63u;
        mm0 = (hdr.z >> sh0) & 63u;
        mm1 = (hdr.z >> sh1) & 63u;
    } else {
        const int sh0 = (p - 2) * 16;
        const int sh1 = sh0 + 8;
        sc0 = ((hdr.w >> sh0) & 0xFu)       | (((hdr.y >> (sh0 + 6)) & 3u) << 4);
        sc1 = ((hdr.w >> sh1) & 0xFu)       | (((hdr.y >> (sh1 + 6)) & 3u) << 4);
        mm0 = ((hdr.w >> (sh0 + 4)) & 0xFu) | (((hdr.z >> (sh0 + 6)) & 3u) << 4);
        mm1 = ((hdr.w >> (sh1 + 4)) & 0xFu) | (((hdr.z >> (sh1 + 6)) & 3u) << 4);
    }
    d0h = static_cast<_Float16>(dw * static_cast<float>(sc0)); m0h = static_cast<_Float16>(dmin * static_cast<float>(mm0));
    d1h = static_cast<_Float16>(dw * static_cast<float>(sc1)); m1h = static_cast<_Float16>(dmin * static_cast<float>(mm1));
}

template <bool GATE_UP>
__global__ __launch_bounds__(256) void k_gemm_wmma_q4k_f16x_mg(
    Q4KGemmSegs segs,                     // MULTI mode
    const block_q4_K * __restrict__ Wg,   // GATE_UP mode
    const block_q4_K * __restrict__ Wu,   // GATE_UP mode
    uint16_t * __restrict__ H_out,        // GATE_UP mode: FP16 [M, N_gu]
    int32_t N_gu,
    const _Float16 * __restrict__ X_f16,
    int32_t M,
    int32_t K) {
    __shared__ alignas(16) _Float16 x_sh[2][128][32]; // 16 KiB
    __shared__ alignas(16) _Float16 w_sh[2][128][32]; // 16 KiB

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int lane_i = lane & 15;
    const int lane_h = lane >> 4;
    const int wm     = wid >> 2;
    const int wn     = wid & 3;
    const int m0     = blockIdx.y * 128;
    const int n_sb_k = K >> 8;
    const int r_ld   = tid >> 1;
    const int h_ld   = tid & 1;

    int n0 = 0, N = 0;
    float * Y = nullptr;
    const block_q4_K * w_row = nullptr;
    if constexpr (GATE_UP) {
        n0 = blockIdx.x * 64;
        N = N_gu;
        if (n0 >= N || m0 >= M) return;
        const int gn = n0 + (r_ld & 63);
        if (gn < N) w_row = ((r_ld < 64) ? Wg : Wu) + static_cast<size_t>(gn) * n_sb_k;
    } else {
        const int bx = blockIdx.x;
        int s = 0;
        while (s + 1 < segs.n_segs && bx >= segs.tile_end[s]) ++s;
        const int t0 = (s == 0) ? 0 : segs.tile_end[s - 1];
        n0 = (bx - t0) * 128;
        N = segs.N[s];
        Y = segs.Y[s];
        if (n0 >= N || m0 >= M) return;
        const int gn = n0 + r_ld;
        if (gn < N) w_row = static_cast<const block_q4_K *>(segs.W[s]) + static_cast<size_t>(gn) * n_sb_k;
    }

    floatx8_t acc[4][2];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int n_pairs = n_sb_k * 4;
    const int gm_ld   = m0 + r_ld;
    const int c0_swz  = ((h_ld * 2 + 0) ^ (r_ld & 3)) * 8;
    const int c1_swz  = ((h_ld * 2 + 1) ^ (r_ld & 3)) * 8;
    const int r_swz   = lane_i & 3;
    // B-fragment LDS rows: MULTI = 32 contiguous columns per warp; GATE_UP = gate rows [0,64) and up rows
    // [64,128) for the same 16 output columns (row & 3 == lane_i & 3 in both, so the XOR swizzle holds).
    const int b_row0 = GATE_UP ? (wn * 16 + lane_i) : (wn * 32 + lane_i);
    const int b_row1 = GATE_UP ? (64 + wn * 16 + lane_i) : (wn * 32 + 16 + lane_i);

    const _Float16 * x_row = (gm_ld < M) ? (X_f16 + static_cast<size_t>(gm_ld) * K + h_ld * 16) : nullptr;

    auto load_x_step = [&](int k_step, uint4 & x0, uint4 & x1) __attribute__((always_inline)) {
        if (x_row) {
            const _Float16 * xp = x_row + static_cast<size_t>(k_step) * 32;
            x0 = *reinterpret_cast<const uint4 *>(xp + 0);
            x1 = *reinterpret_cast<const uint4 *>(xp + 8);
        } else {
            x0 = make_uint4(0, 0, 0, 0);
            x1 = make_uint4(0, 0, 0, 0);
        }
    };
    auto run_wmma_step = [&](int buf) __attribute__((always_inline)) {
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            const int k_off = ((kh * 2 + lane_h) ^ r_swz) * 8;
            halfx8_t a_f[4], b_f[2];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) a_f[mi] = load_f16x8_lds_mg(&x_sh[buf][wm * 64 + mi * 16 + lane_i][k_off]);
            b_f[0] = load_f16x8_lds_mg(&w_sh[buf][b_row0][k_off]);
            b_f[1] = load_f16x8_lds_mg(&w_sh[buf][b_row1][k_off]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi)
                #pragma unroll
                for (int ni = 0; ni < 2; ++ni)
                    acc[mi][ni] = wmma_f32_16x16x16_f16_mg(a_f[mi], b_f[ni], acc[mi][ni]);
        }
    };

    uint4 hdr = w_row ? *reinterpret_cast<const uint4 *>(&w_row[0]) : make_uint4(0, 0, 0, 0);
    uint4 qv  = w_row ? load_u128_unaligned(w_row[0].qs + h_ld * 16) : make_uint4(0, 0, 0, 0);
    uint4 x0, x1;
    load_x_step(0, x0, x1);
    _Float16 d0h, m0h, d1h, m1h;
    decode_q4k_pair_scales_mg(hdr, 0, d0h, m0h, d1h, m1h);
    {
        const halfx8_t w0 = q4k_lo_u8x8_to_f16_mg(qv.x, qv.y, d0h, m0h);
        const halfx8_t w1 = q4k_lo_u8x8_to_f16_mg(qv.z, qv.w, d0h, m0h);
        __builtin_memcpy(&w_sh[0][r_ld][c0_swz], &w0, 16);
        __builtin_memcpy(&w_sh[0][r_ld][c1_swz], &w1, 16);
        *reinterpret_cast<uint4 *>(&x_sh[0][r_ld][c0_swz]) = x0;
        *reinterpret_cast<uint4 *>(&x_sh[0][r_ld][c1_swz]) = x1;
    }
    __syncthreads();

    for (int p_idx = 0; p_idx < n_pairs; ++p_idx) {
        uint4 x1a, x1b;
        load_x_step(p_idx * 2 + 1, x1a, x1b);
        run_wmma_step(0);
        {
            const halfx8_t w0 = q4k_hi_u8x8_to_f16_mg(qv.x, qv.y, d1h, m1h);
            const halfx8_t w1 = q4k_hi_u8x8_to_f16_mg(qv.z, qv.w, d1h, m1h);
            __builtin_memcpy(&w_sh[1][r_ld][c0_swz], &w0, 16);
            __builtin_memcpy(&w_sh[1][r_ld][c1_swz], &w1, 16);
            *reinterpret_cast<uint4 *>(&x_sh[1][r_ld][c0_swz]) = x1a;
            *reinterpret_cast<uint4 *>(&x_sh[1][r_ld][c1_swz]) = x1b;
        }
        __syncthreads();

        const int np = p_idx + 1;
        uint4 qv_n = make_uint4(0, 0, 0, 0);
        uint4 hdr_n = hdr;
        uint4 x0a, x0b;
        if (np < n_pairs) {
            const int nib = np >> 2;
            const int np4 = np & 3;
            if (w_row) {
                if (np4 == 0) hdr_n = *reinterpret_cast<const uint4 *>(&w_row[nib]);
                qv_n = load_u128_unaligned(w_row[nib].qs + np4 * 32 + h_ld * 16);
            }
            load_x_step(np * 2, x0a, x0b);
        }
        run_wmma_step(1);
        if (np < n_pairs) {
            hdr = hdr_n;
            _Float16 d0_n, m0_n, d1_n, m1_n;
            decode_q4k_pair_scales_mg(hdr, np & 3, d0_n, m0_n, d1_n, m1_n);
            const halfx8_t w0 = q4k_lo_u8x8_to_f16_mg(qv_n.x, qv_n.y, d0_n, m0_n);
            const halfx8_t w1 = q4k_lo_u8x8_to_f16_mg(qv_n.z, qv_n.w, d0_n, m0_n);
            __builtin_memcpy(&w_sh[0][r_ld][c0_swz], &w0, 16);
            __builtin_memcpy(&w_sh[0][r_ld][c1_swz], &w1, 16);
            *reinterpret_cast<uint4 *>(&x_sh[0][r_ld][c0_swz]) = x0a;
            *reinterpret_cast<uint4 *>(&x_sh[0][r_ld][c1_swz]) = x0b;
            qv = qv_n; d1h = d1_n; m1h = m1_n;
            __syncthreads();
        }
    }

    if constexpr (GATE_UP) {
        const int col_n = n0 + wn * 16 + lane_i;
        if (col_n < N) {
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int mb = m0 + wm * 64 + mi * 16 + lane_h * 8;
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int row_m = mb + l;
                    if (row_m < M) {
                        const float g = acc[mi][0][l];
                        const float u = acc[mi][1][l];
                        const float y = (g / (1.0f + __expf(-g))) * u; // identical to k_swiglu_f16
                        H_out[static_cast<size_t>(row_m) * N + col_n] = fp32_to_fp16(y);
                    }
                }
            }
        }
    } else {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int col_n = n0 + wn * 32 + ni * 16 + lane_i;
            if (col_n >= N) continue;
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int mb = m0 + wm * 64 + mi * 16 + lane_h * 8;
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    const int row_m = mb + l;
                    if (row_m < M) Y[static_cast<size_t>(row_m) * N + col_n] = acc[mi][ni][l];
                }
            }
        }
    }
}

bool launch_gemm_wmma_q4k_f16x_multi(
    hipStream_t stream,
    const Q4KGemmSeg * segs,
    int32_t n_segs,
    const uint16_t * X_f16,
    int32_t M,
    int32_t K) {
    if (n_segs < 1 || n_segs > Q4KGemmSegs::kMax || M <= 0 || K <= 0 || (K & 255) != 0) return false;
    Q4KGemmSegs p{};
    int32_t tiles = 0;
    for (int32_t s = 0; s < n_segs; ++s) {
        if (!segs[s].W || !segs[s].Y || segs[s].N <= 0) return false;
        p.W[s] = segs[s].W;
        p.Y[s] = segs[s].Y;
        p.N[s] = segs[s].N;
        tiles += (segs[s].N + 127) / 128;
        p.tile_end[s] = tiles;
    }
    p.n_segs = n_segs;
    k_gemm_wmma_q4k_f16x_mg<false><<<dim3(tiles, (M + 127) / 128), dim3(256), 0, stream>>>(
        p, nullptr, nullptr, nullptr, 0, reinterpret_cast<const _Float16 *>(X_f16), M, K);
    return true;
}

bool launch_gemm_wmma_q4k_gate_up_swiglu_f16(
    hipStream_t stream,
    const void * W_gate_q4k,
    const void * W_up_q4k,
    const uint16_t * X_f16,
    uint16_t * H_f16,
    int32_t M,
    int32_t N,
    int32_t K) {
    if (!W_gate_q4k || !W_up_q4k || M <= 0 || N <= 0 || K <= 0 || (K & 255) != 0) return false;
    k_gemm_wmma_q4k_f16x_mg<true><<<dim3((N + 63) / 64, (M + 127) / 128), dim3(256), 0, stream>>>(
        Q4KGemmSegs{}, static_cast<const block_q4_K *>(W_gate_q4k), static_cast<const block_q4_K *>(W_up_q4k),
        H_f16, N, reinterpret_cast<const _Float16 *>(X_f16), M, K);
    return true;
}

// ---- 9. TP2 AllReduce transports (Muse-owned signal array, shared g4 ring data slots) ----
// Same rounding as g4 fp32_to_bf16_rne (kernels_fast.hip): every BF16 wire value is bitwise identical.
__device__ __forceinline__ uint16_t mg_fp32_to_bf16_rne(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ float mg_bf16_to_fp32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

__device__ __forceinline__ void mg_spin_wait(const int * sig, int lo, int hi, int * err_word, int token,
                                             uint64_t timeout_ticks) {
    uint64_t t0 = 0;
    uint32_t spin = 0;
    while (true) {
        const int v = __hip_atomic_load(sig, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        if (v >= lo && v <= hi) break;
        __builtin_amdgcn_s_sleep(2);
        if (timeout_ticks != 0 && ((++spin) & 1023u) == 0u) {
            const uint64_t now = wall_clock64();
            if (t0 == 0) {
                t0 = now;
            } else if (now - t0 > timeout_ticks) {
                __hip_atomic_store(err_word, token, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                __threadfence_system();
                break;
            }
        }
    }
}

// Wide Q8-32 prefill AllReduce.
// Why g4 k_tp2_allreduce_q8 tops out near ~3 GB/s on the 9060's x4 link: 16 blocks x 8 waves each keep ONE
// 128-byte code read + one 8-byte scale read in flight (~17 KB outstanding), which at 3-4 us host round trip
// is the whole bandwidth-delay budget. Here a wave moves one 544-byte tile per access (16 B per lane + 32 B of
// scales adjacent to the codes), up to 64 blocks run (~280 KB in flight), and a 4-slice pipeline overlaps
// TX of slice s with RX of slice s-1. Tile layout: [16 x FP16 scale][512 x int8], scale k covers floats
// [32k, 32k + 32) of the tile, exactly the g4 Q8-32 grouping, so sums are bitwise identical.
constexpr int kQ8TileFloats = 512;
constexpr int kQ8TileBytes = 544;
constexpr int kQ8Pipe = 4;

__global__ __launch_bounds__(256) void k_tp2_allreduce_q8_wide(
    float * __restrict__ data,
    uint8_t * __restrict__ my_slot,
    const uint8_t * __restrict__ peer_slot,
    int * my_sig,
    const int * peer_sig,
    int * my_err,
    int token,
    uint64_t timeout_ticks,
    int64_t n_tiles) {
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int blk = blockIdx.x;
    const int nblk = gridDim.x;

    const int64_t chunk = (n_tiles + nblk - 1) / nblk;
    const int64_t t_beg = static_cast<int64_t>(blk) * chunk;
    const int64_t t_end = (t_beg + chunk < n_tiles) ? (t_beg + chunk) : n_tiles;
    const int64_t cnt = (t_end > t_beg) ? (t_end - t_beg) : 0;
    const int64_t slice_len = (cnt + kQ8Pipe - 1) / kQ8Pipe;
    const int tok_base = token * 16;

    auto write_slice = [&](int sl) __attribute__((always_inline)) {
        const int64_t sb = t_beg + static_cast<int64_t>(sl) * slice_len;
        const int64_t se = (sb + slice_len < t_end) ? (sb + slice_len) : t_end;
        for (int64_t t = sb + wid; t < se; t += 8) {
            float4 * src = reinterpret_cast<float4 *>(data + t * kQ8TileFloats + lane * 16);
            float4 f[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) f[k] = src[k];
            float am = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k)
                am = fmaxf(am, fmaxf(fmaxf(fabsf(f[k].x), fabsf(f[k].y)), fmaxf(fabsf(f[k].z), fabsf(f[k].w))));
            am = fmaxf(am, __shfl_xor(am, 1, 32)); // lanes 2j, 2j+1 = one 32-value Q8 group
            const uint16_t sc_h = fp32_to_fp16(am * (1.0f / 127.0f));
            const float sc = fp16_to_fp32(sc_h);
            const float isc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            uint32_t packed[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int q0 = max(-127, min(127, __float2int_rn(f[k].x * isc)));
                const int q1 = max(-127, min(127, __float2int_rn(f[k].y * isc)));
                const int q2 = max(-127, min(127, __float2int_rn(f[k].z * isc)));
                const int q3 = max(-127, min(127, __float2int_rn(f[k].w * isc)));
                packed[k] = (static_cast<uint32_t>(q0) & 0xFFu) | ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
                            ((static_cast<uint32_t>(q2) & 0xFFu) << 16) | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
                src[k] = make_float4(static_cast<float>(q0) * sc, static_cast<float>(q1) * sc,
                                     static_cast<float>(q2) * sc, static_cast<float>(q3) * sc);
            }
            uint8_t * tile = my_slot + t * kQ8TileBytes;
            *reinterpret_cast<uint4 *>(tile + 32 + lane * 16) = make_uint4(packed[0], packed[1], packed[2], packed[3]);
            if ((lane & 1) == 0) *reinterpret_cast<uint16_t *>(tile + (lane >> 1) * 2) = sc_h;
        }
        __threadfence_system(); // every wave's wire stores complete before the block publishes the slice
        __syncthreads();
        if (tid == 0)
            __hip_atomic_store(&my_sig[blk], tok_base + sl + 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    };

    auto read_slice = [&](int sl) __attribute__((always_inline)) {
        if (tid == 0) mg_spin_wait(&peer_sig[blk], tok_base + sl + 1, tok_base + kQ8Pipe, my_err, token, timeout_ticks);
        __syncthreads();
        const int64_t sb = t_beg + static_cast<int64_t>(sl) * slice_len;
        const int64_t se = (sb + slice_len < t_end) ? (sb + slice_len) : t_end;
        for (int64_t t = sb + wid; t < se; t += 8) {
            const uint8_t * tile = peer_slot + t * kQ8TileBytes;
            const uint4 pq = *reinterpret_cast<const uint4 *>(tile + 32 + lane * 16);
            const float psc = fp16_to_fp32(*reinterpret_cast<const uint16_t *>(tile + (lane >> 1) * 2));
            const uint32_t pw[4] = {pq.x, pq.y, pq.z, pq.w};
            float4 * dst = reinterpret_cast<float4 *>(data + t * kQ8TileFloats + lane * 16);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t p4 = pw[k];
                float4 d = dst[k];
                d.x += static_cast<float>(static_cast<int8_t>( p4        & 0xFFu)) * psc;
                d.y += static_cast<float>(static_cast<int8_t>((p4 >>  8) & 0xFFu)) * psc;
                d.z += static_cast<float>(static_cast<int8_t>((p4 >> 16) & 0xFFu)) * psc;
                d.w += static_cast<float>(static_cast<int8_t>((p4 >> 24) & 0xFFu)) * psc;
                dst[k] = d;
            }
        }
    };

    // Publish slice s before consuming the peer's slice s-1: deadlock-free and full duplex.
    for (int sl = 0; sl < kQ8Pipe; ++sl) {
        write_slice(sl);
        if (sl > 0) read_slice(sl - 1);
    }
    read_slice(kQ8Pipe - 1);
}

// Full-duplex variant of the wide Q8-32 AllReduce. In k_tp2_allreduce_q8_wide every wave alternates "write slice
// s" (TX: stores into the own host slot) and "read slice s-1" (RX: loads of the peer slot), and all 64 blocks move
// in near lockstep, so the 9060's x4 link mostly carries one direction at a time (~3.2 GB/s each way measured
// against ~6.5 GB/s per direction available). Here waves 0..3 only transmit and waves 4..7 only receive:
//   TX wave   slice s: quantize own tiles -> wire + own dequantized values back into data (same code as wide),
//             system fence, LDS tx_done[s]++; the 4th TX wave publishes my_sig = token * 16 + s + 1.
//   RX waves  slice s: wave 4 lane 0 polls the peer's signal and raises rx_ready[s] in LDS; every RX wave waits
//             for rx_ready[s] and tx_done[s] == 4 (its tiles already hold the own dequantized values), then adds
//             the peer's dequantized codes.
// TX never waits on anything remote, RX waits on the peer's TX and the local TX only: deadlock-free, and both link
// directions stay busy for the whole call. Wire bytes, per-element arithmetic and order are the wide kernel's:
// bitwise identical results. 8 slices (signal values token * 16 + 1 .. + 8).
constexpr int kQ8DuplexPipe = 8;
constexpr int kQ8DuplexTxWaves = 4;

__global__ __launch_bounds__(256) void k_tp2_allreduce_q8_duplex(
    float * __restrict__ data,
    uint8_t * __restrict__ my_slot,
    const uint8_t * __restrict__ peer_slot,
    int * my_sig,
    const int * peer_sig,
    int * my_err,
    int token,
    uint64_t timeout_ticks,
    int64_t n_tiles) {
    __shared__ int tx_done[kQ8DuplexPipe];
    __shared__ int rx_ready[kQ8DuplexPipe];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int blk = blockIdx.x;
    const int nblk = gridDim.x;
    if (tid < kQ8DuplexPipe) { tx_done[tid] = 0; rx_ready[tid] = 0; }
    __syncthreads();

    const int64_t chunk = (n_tiles + nblk - 1) / nblk;
    const int64_t t_beg = static_cast<int64_t>(blk) * chunk;
    const int64_t t_end = (t_beg + chunk < n_tiles) ? (t_beg + chunk) : n_tiles;
    const int64_t cnt = (t_end > t_beg) ? (t_end - t_beg) : 0;
    const int64_t slice_len = (cnt + kQ8DuplexPipe - 1) / kQ8DuplexPipe;
    const int tok_base = token * 16;

    if (wid < kQ8DuplexTxWaves) {
        for (int sl = 0; sl < kQ8DuplexPipe; ++sl) {
            const int64_t sb = t_beg + static_cast<int64_t>(sl) * slice_len;
            const int64_t se = (sb + slice_len < t_end) ? (sb + slice_len) : t_end;
            for (int64_t t = sb + wid; t < se; t += kQ8DuplexTxWaves) {
                float4 * src = reinterpret_cast<float4 *>(data + t * kQ8TileFloats + lane * 16);
                float4 f[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) f[k] = src[k];
                float am = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k)
                    am = fmaxf(am, fmaxf(fmaxf(fabsf(f[k].x), fabsf(f[k].y)), fmaxf(fabsf(f[k].z), fabsf(f[k].w))));
                am = fmaxf(am, __shfl_xor(am, 1, 32)); // lanes 2j, 2j+1 = one 32-value Q8 group
                const uint16_t sc_h = fp32_to_fp16(am * (1.0f / 127.0f));
                const float sc = fp16_to_fp32(sc_h);
                const float isc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
                uint32_t packed[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int q0 = max(-127, min(127, __float2int_rn(f[k].x * isc)));
                    const int q1 = max(-127, min(127, __float2int_rn(f[k].y * isc)));
                    const int q2 = max(-127, min(127, __float2int_rn(f[k].z * isc)));
                    const int q3 = max(-127, min(127, __float2int_rn(f[k].w * isc)));
                    packed[k] = (static_cast<uint32_t>(q0) & 0xFFu) | ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
                                ((static_cast<uint32_t>(q2) & 0xFFu) << 16) | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
                    src[k] = make_float4(static_cast<float>(q0) * sc, static_cast<float>(q1) * sc,
                                         static_cast<float>(q2) * sc, static_cast<float>(q3) * sc);
                }
                uint8_t * tile = my_slot + t * kQ8TileBytes;
                *reinterpret_cast<uint4 *>(tile + 32 + lane * 16) = make_uint4(packed[0], packed[1], packed[2], packed[3]);
                if ((lane & 1) == 0) *reinterpret_cast<uint16_t *>(tile + (lane >> 1) * 2) = sc_h;
            }
            __threadfence_system(); // this wave's wire stores and data write-backs are performed
            if (lane == 0) {
                const int prev = __hip_atomic_fetch_add(&tx_done[sl], 1, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_WORKGROUP);
                if (prev == kQ8DuplexTxWaves - 1)
                    __hip_atomic_store(&my_sig[blk], tok_base + sl + 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
        return;
    }

    const int rw = wid - kQ8DuplexTxWaves;
    for (int sl = 0; sl < kQ8DuplexPipe; ++sl) {
        if (rw == 0 && lane == 0) {
            mg_spin_wait(&peer_sig[blk], tok_base + sl + 1, tok_base + kQ8DuplexPipe, my_err, token, timeout_ticks);
            __hip_atomic_store(&rx_ready[sl], 1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_WORKGROUP);
        }
        while (__hip_atomic_load(&rx_ready[sl], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_WORKGROUP) == 0) __builtin_amdgcn_s_sleep(1);
        while (__hip_atomic_load(&tx_done[sl], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_WORKGROUP) < kQ8DuplexTxWaves)
            __builtin_amdgcn_s_sleep(1);
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent"); // the TX waves' data write-backs (possibly the other CU's L0)
        const int64_t sb = t_beg + static_cast<int64_t>(sl) * slice_len;
        const int64_t se = (sb + slice_len < t_end) ? (sb + slice_len) : t_end;
        for (int64_t t = sb + rw; t < se; t += 8 - kQ8DuplexTxWaves) {
            const uint8_t * tile = peer_slot + t * kQ8TileBytes;
            const uint4 pq = *reinterpret_cast<const uint4 *>(tile + 32 + lane * 16);
            const float psc = fp16_to_fp32(*reinterpret_cast<const uint16_t *>(tile + (lane >> 1) * 2));
            const uint32_t pw[4] = {pq.x, pq.y, pq.z, pq.w};
            float4 * dst = reinterpret_cast<float4 *>(data + t * kQ8TileFloats + lane * 16);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t p4 = pw[k];
                float4 d = dst[k];
                d.x += static_cast<float>(static_cast<int8_t>( p4        & 0xFFu)) * psc;
                d.y += static_cast<float>(static_cast<int8_t>((p4 >>  8) & 0xFFu)) * psc;
                d.z += static_cast<float>(static_cast<int8_t>((p4 >> 16) & 0xFFu)) * psc;
                d.w += static_cast<float>(static_cast<int8_t>((p4 >> 24) & 0xFFu)) * psc;
                dst[k] = d;
            }
        }
    }
}

bool launch_tp2_allreduce_q8_wide(
    hipStream_t stream, const ArRing & ring, int slot, int token, float * data, int64_t n_elems, bool duplex,
    int max_blocks) {
    if (n_elems <= kArBf16MaxElems || (n_elems % kQ8TileFloats) != 0 || !ring.sig) return false;
    const int64_t n_tiles = n_elems / kQ8TileFloats;
    if (static_cast<size_t>(n_tiles) * kQ8TileBytes > ring.slot_elems * sizeof(float)) return false;
    const int64_t want = n_tiles / 16; // >= 16 tiles (2 per wave) per block
    const int nblk = static_cast<int>(want < 1 ? 1 : (want > max_blocks ? max_blocks : want));
    const int r = ring.rank, peer = 1 - r;
    auto * my_slot = reinterpret_cast<uint8_t *>(ring.buf[r] + static_cast<size_t>(slot) * ring.slot_elems);
    const auto * peer_slot = reinterpret_cast<const uint8_t *>(ring.buf[peer] + static_cast<size_t>(slot) * ring.slot_elems);
    int * my_sig = ring.sig + (static_cast<size_t>(slot) * 2 + r) * kArSigPerRank;
    const int * peer_sig = ring.sig + (static_cast<size_t>(slot) * 2 + peer) * kArSigPerRank;
    if (duplex)
        k_tp2_allreduce_q8_duplex<<<dim3(nblk), dim3(256), 0, stream>>>(
            data, my_slot, peer_slot, my_sig, peer_sig, ring.err + r, token, ring.timeout_ticks, n_tiles);
    else
        k_tp2_allreduce_q8_wide<<<dim3(nblk), dim3(256), 0, stream>>>(
            data, my_slot, peer_slot, my_sig, peer_sig, ring.err + r, token, ring.timeout_ticks, n_tiles);
    return true;
}

// Fused BF16 AllReduce + post-norm, one block (256 threads) per token row. Thread t owns elements
// i = t + 256 j (j < dim / 256): the same element-to-thread map and accumulation order as
// k_post_norm_add_pre_norm_mg, so x / Q8 / F16 outputs are bitwise identical to "g4 BF16 AllReduce + post-norm".
// Compared with that pair it removes one launch, the FP32 [M, dim] AllReduce write-back + re-read, and the
// serialized 4-round-trip peer read of the 1-block g4 kernel: all dim / 256 peer loads of a thread are issued
// before the first use, so the late rank pays one host round trip.
constexpr int kFusedMaxJ = 32; // dim <= 8192

__global__ __launch_bounds__(256) void k_tp2_ar_post_norm_mg(
    ArRing ring,
    const int32_t * token_dev,
    int32_t call_offset,
    int32_t token_imm,
    float * __restrict__ x,
    const float * __restrict__ proj,
    const float * __restrict__ post_w,
    const float * __restrict__ next_pre_w,
    block_q8_1 * __restrict__ next_q8_out,
    uint16_t * __restrict__ next_f16_out,
    int32_t dim,
    float post_eps,
    float pre_eps) {
    // Sums run in source order: no fast-math tree reassociation of the unrolled j loops (the unfused kernel's
    // runtime-bounded loop accumulates strictly in j order).
#pragma clang fp reassociate(off)
    __shared__ float s_warp[8];
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int nj = dim >> 8;

    const int token = token_dev ? (*token_dev + call_offset) : token_imm;
    const int slot = token % g4::TP2AllReduceRing::kSlots;
    const int rank = ring.rank, peer = 1 - rank;
    uint16_t * my_wire = reinterpret_cast<uint16_t *>(ring.buf[rank] + static_cast<size_t>(slot) * ring.slot_elems)
                       + static_cast<size_t>(m) * dim;
    const uint16_t * peer_wire = reinterpret_cast<const uint16_t *>(ring.buf[peer] + static_cast<size_t>(slot) * ring.slot_elems)
                               + static_cast<size_t>(m) * dim;
    int * my_sig = ring.sig + (static_cast<size_t>(slot) * 2 + rank) * kArSigPerRank + kArQ8MaxBlocks + m;
    const int * peer_sig = ring.sig + (static_cast<size_t>(slot) * 2 + peer) * kArSigPerRank + kArQ8MaxBlocks + m;

    float * xrow = x + static_cast<size_t>(m) * dim;
    const float * prow = proj + static_cast<size_t>(m) * dim;

    // 1. Own partial -> BF16 wire (64 B contiguous per wave store) and keep the rounded value in registers.
    float p[kFusedMaxJ];
    #pragma unroll
    for (int j = 0; j < kFusedMaxJ; ++j) {
        if (j < nj) {
            const int i = tid + 256 * j;
            const uint16_t b = mg_fp32_to_bf16_rne(prow[i]);
            my_wire[i] = b;
            p[j] = mg_bf16_to_fp32(b);
        }
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(my_sig, token, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        mg_spin_wait(peer_sig, token, token, ring.err + rank, token, ring.timeout_ticks);
    }
    __syncthreads();

    // 2. Issue every peer load first (one round trip), then sum: own_bf16 + peer_bf16 (g4 order).
    uint16_t pw[kFusedMaxJ];
    #pragma unroll
    for (int j = 0; j < kFusedMaxJ; ++j)
        if (j < nj) pw[j] = peer_wire[tid + 256 * j];
    #pragma unroll
    for (int j = 0; j < kFusedMaxJ; ++j)
        if (j < nj) p[j] += mg_bf16_to_fp32(pw[j]);

    // 3. k_post_norm_add_pre_norm_mg on the reduced row (sums in source order, see the pragma above).
    float ss0 = 0.0f;
    #pragma unroll
    for (int j = 0; j < kFusedMaxJ; ++j) {
        if (j < nj) {
            const float v = p[j];
            ss0 += v * v;
        }
    }
    ss0 = warp_sum32(ss0);
    if (lane == 0) s_warp[wid] = ss0;
    __syncthreads();
    if (wid == 0) {
        float sum = (lane < 8) ? s_warp[lane] : 0.0f;
        sum = warp_sum32(sum);
        if (lane == 0) s_warp[0] = rsqrtf(sum / static_cast<float>(dim) + post_eps);
    }
    __syncthreads();
    const float inv_post = s_warp[0];

    float ss1 = 0.0f;
    #pragma unroll
    for (int j = 0; j < kFusedMaxJ; ++j) {
        if (j < nj) {
            const int i = tid + 256 * j;
            const float nv = xrow[i] + p[j] * inv_post * post_w[i];
            xrow[i] = nv;
            p[j] = nv; // p now holds the updated residual row
            ss1 += nv * nv;
        }
    }
    if (!next_pre_w) return;

    ss1 = warp_sum32(ss1);
    __syncthreads(); // s_warp[0] (inv_post) was read by every wave above
    if (lane == 0) s_warp[wid] = ss1;
    __syncthreads();
    if (wid == 0) {
        float sum = (lane < 8) ? s_warp[lane] : 0.0f;
        sum = warp_sum32(sum);
        if (lane == 0) s_warp[0] = rsqrtf(sum / static_cast<float>(dim) + pre_eps);
    }
    __syncthreads();
    const float inv_pre = s_warp[0];

    // Q8_1 block b32 = wid + 8 j covers elements 256 j + 32 wid + lane = this thread's element j.
    const int n_blocks32 = dim >> 5;
    block_q8_1 * qrow = next_q8_out ? (next_q8_out + static_cast<size_t>(m) * n_blocks32) : nullptr;
    uint16_t * frow = next_f16_out ? (next_f16_out + static_cast<size_t>(m) * dim) : nullptr;
    #pragma unroll
    for (int j = 0; j < kFusedMaxJ; ++j) {
        if (j < nj) {
            const int b32 = wid + 8 * j;
            const int idx = b32 * 32 + lane;
            const float y = p[j] * inv_pre * next_pre_w[idx];
            if (frow) frow[idx] = fp32_to_fp16(y);
            if (qrow) {
                const float amax = warp_max32(fabsf(y));
                const float d = amax / 127.0f;
                const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                int q = __float2int_rn(y * inv_d);
                q = max(-127, min(127, q));
                const int32_t sum_q = warp_sum32_i32(q);
                qrow[b32].qs[lane] = static_cast<int8_t>(q);
                if (lane == 0) {
                    qrow[b32].d = d;
                    qrow[b32].s = d * static_cast<float>(sum_q);
                    qrow[b32].pad[0] = 0;
                    qrow[b32].pad[1] = 0;
                }
            }
        }
    }
}

bool launch_tp2_ar_post_norm_mg(
    hipStream_t stream, const ArRing & ring,
    const int32_t * token_dev, int32_t call_offset, int32_t token_imm,
    float * x, const float * proj, const float * post_w, const float * next_pre_w,
    block_q8_1 * next_q8_out, uint16_t * next_f16_out,
    int32_t M, int32_t dim, float post_eps, float pre_eps) {
    if (M <= 0 || M > kArFusedMaxRows || (dim & 255) != 0 || (dim >> 8) > kFusedMaxJ || !ring.sig) return false;
    if (static_cast<int64_t>(M) * dim > kArBf16MaxElems) return false;
    if (static_cast<size_t>(M) * dim > ring.slot_elems * 2) return false; // BF16 wire: 2 values per float slot
    k_tp2_ar_post_norm_mg<<<dim3(M), dim3(256), 0, stream>>>(
        ring, token_dev, call_offset, token_imm, x, proj, post_w, next_pre_w, next_q8_out, next_f16_out,
        dim, post_eps, pre_eps);
    return true;
}

// DFlash-2 drafter kernels (Muse-owned, not on the target path).
// ---- 10. Prefill FP8 E4M3 block-scaled WMMA GEMMs over Q4_K weights (MOFU_MUSE_FP8) ----
// v_wmma_f32_16x16x16_fp8_fp8 runs at twice the FP16 rate. Each workgroup computes a 128 x 128 tile (MULTI, B64) or
// 128 rows x 64 gate + 64 up columns (GATE_UP) in 8 waves of 64 x 32, BK = 64 per double-buffered LDS stage (16 KiB
// of X + 16 KiB of W codes). A thread dequantizes 32 Q4_K weights of one row per stage in FP32 and encodes them as E4M3
// with the row's per-superblock (B256) or per-64-pair (B64) amax scale, exactly like the activation tiles. B256
// accumulates a superblock's 4 stages in unscaled FP32 and rescales once per 256 K; B64 rescales every stage.
// The 16-byte chunks of a 64-byte LDS row are XOR-swizzled by (row >> 1) & 3: no bank conflicts on the 16-byte stores
// or the 8-byte WMMA fragment loads. Grids run in groups of 8 N tiles over all M tiles (L2 reuse of the weights).
using int32x2_mg = __attribute__((__vector_size__(2 * sizeof(int)))) int;

__device__ __forceinline__ floatx8_t wmma_f32_16x16x16_fp8_mg(int32x2_mg a, int32x2_mg b, floatx8_t c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c);
#else
    (void)a; (void)b;
    return c;
#endif
}

// Barrier for LDS hand-offs only: no wait on outstanding global loads (the next stage's prefetch stays in flight).
__device__ __forceinline__ void lds_barrier_mg() {
#if defined(__HIP_DEVICE_COMPILE__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#endif
}

__device__ __forceinline__ int32x2_mg load_fp8x8_lds_mg(const uint8_t * p) {
    int32x2_mg v;
    __builtin_memcpy(&v, p, 8);
    return v;
}

// Groups of 8 N tiles sweep all M tiles before the next group starts.
__device__ __forceinline__ void fp8_tile_order(int & m_tile, int & n_tile) {
    constexpr uint32_t kGrp = 8;
    const uint32_t gx = gridDim.x, gy = gridDim.y;
    const uint32_t flat = blockIdx.y * gx + blockIdx.x;
    const uint32_t gs = kGrp * gy;
    const uint32_t grp = flat / gs;
    const uint32_t rem = flat - grp * gs;
    const uint32_t n0g = grp * kGrp;
    const uint32_t gw = (gx - n0g < kGrp) ? (gx - n0g) : kGrp;
    const uint32_t mt = rem / gw;
    m_tile = static_cast<int>(mt);
    n_tile = static_cast<int>(n0g + (rem - mt * gw));
}

__device__ __forceinline__ void q4k_pair_scales_f32(const uint4 & hdr, int p, float & d0, float & m0, float & d1, float & m1) {
    const float dw   = fp16_to_fp32(static_cast<uint16_t>(hdr.x & 0xFFFFu));
    const float dmin = fp16_to_fp32(static_cast<uint16_t>(hdr.x >> 16));
    uint32_t sc0, mm0, sc1, mm1;
    if (p < 2) {
        const int sh0 = p * 16;
        const int sh1 = sh0 + 8;
        sc0 = (hdr.y >> sh0) & 63u;
        sc1 = (hdr.y >> sh1) & 63u;
        mm0 = (hdr.z >> sh0) & 63u;
        mm1 = (hdr.z >> sh1) & 63u;
    } else {
        const int sh0 = (p - 2) * 16;
        const int sh1 = sh0 + 8;
        sc0 = ((hdr.w >> sh0) & 0xFu)       | (((hdr.y >> (sh0 + 6)) & 3u) << 4);
        sc1 = ((hdr.w >> sh1) & 0xFu)       | (((hdr.y >> (sh1 + 6)) & 3u) << 4);
        mm0 = ((hdr.w >> (sh0 + 4)) & 0xFu) | (((hdr.z >> (sh0 + 6)) & 3u) << 4);
        mm1 = ((hdr.w >> (sh1 + 4)) & 0xFu) | (((hdr.z >> (sh1 + 6)) & 3u) << 4);
    }
    d0 = dw * static_cast<float>(sc0);
    m0 = dmin * static_cast<float>(mm0);
    d1 = dw * static_cast<float>(sc1);
    m1 = dmin * static_cast<float>(mm1);
}

// Bound of |q * d - m| (q = 0..15) over the 8 sub-blocks of a Q4_K superblock.
__device__ __forceinline__ float q4k_superblock_amax(const uint4 & hdr) {
    float amax = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float d0, m0, d1, m1;
        q4k_pair_scales_f32(hdr, p, d0, m0, d1, m1);
        amax = fmaxf(amax, fmaxf(fmaxf(m0, 15.0f * d0 - m0), fmaxf(m1, 15.0f * d1 - m1)));
    }
    return amax;
}

// 4 nibbles (one per byte, 0..15) -> 4 E4M3 codes of q * ds + nms.
__device__ __forceinline__ uint32_t q4x4_to_fp8(uint32_t q4, float ds, float nms) {
    const float f0 = static_cast<float>(q4 & 0xFFu) * ds + nms;
    const float f1 = static_cast<float>((q4 >> 8) & 0xFFu) * ds + nms;
    const float f2 = static_cast<float>((q4 >> 16) & 0xFFu) * ds + nms;
    const float f3 = static_cast<float>(q4 >> 24) * ds + nms;
    return fp8_pack_hi(f2, f3, fp8_pack_lo(f0, f1));
}

// 32 weights of one row and pair (16 bytes: low nibbles = K 0..31 of the pair's first sub-block slice of this thread,
// high nibbles = the second) scaled by inv_ws -> two 16-byte groups of E4M3 codes.
__device__ __forceinline__ void q4k_pair_to_fp8(const uint4 & qv, float d0, float m0, float d1, float m1, float inv_ws,
                                                uint4 & wl, uint4 & wh) {
    const float ds0 = d0 * inv_ws, nms0 = -m0 * inv_ws;
    const float ds1 = d1 * inv_ws, nms1 = -m1 * inv_ws;
    wl.x = q4x4_to_fp8(qv.x & 0x0F0F0F0Fu, ds0, nms0);
    wl.y = q4x4_to_fp8(qv.y & 0x0F0F0F0Fu, ds0, nms0);
    wl.z = q4x4_to_fp8(qv.z & 0x0F0F0F0Fu, ds0, nms0);
    wl.w = q4x4_to_fp8(qv.w & 0x0F0F0F0Fu, ds0, nms0);
    wh.x = q4x4_to_fp8((qv.x >> 4) & 0x0F0F0F0Fu, ds1, nms1);
    wh.y = q4x4_to_fp8((qv.y >> 4) & 0x0F0F0F0Fu, ds1, nms1);
    wh.z = q4x4_to_fp8((qv.z >> 4) & 0x0F0F0F0Fu, ds1, nms1);
    wh.w = q4x4_to_fp8((qv.w >> 4) & 0x0F0F0F0Fu, ds1, nms1);
}

// GATE_UP = false: MULTI segments -> FP32 Y. GATE_UP = true: SiLU(gate) * up -> Fp8Tile64 H through a 32 KiB LDS
// union with the stage buffers (the epilogue quantizes each row's 64 columns with one scale).
template <bool GATE_UP>
__global__ __launch_bounds__(256) void k_gemm_fp8_b256_mg(
    Q4KGemmSegs segs,
    const block_q4_K * __restrict__ Wg,
    const block_q4_K * __restrict__ Wu,
    Fp8Tile64 * __restrict__ H_out,
    int32_t N_gu,
    const Fp8Tile256 * __restrict__ X_tiles,
    int32_t M,
    int32_t K) {
    __shared__ union {
        struct {
            alignas(16) uint8_t x[2][128][64];
            alignas(16) uint8_t w[2][128][64];
        } g;
        float h[128][64];
    } smem;
    __shared__ float x_sc_sh[2][128];
    __shared__ float w_sc_sh[2][128];

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int lane_i = lane & 15;
    const int lane_h = lane >> 4;
    const int wm     = wid >> 2;
    const int wn     = wid & 3;
    const int n_sb_k = K >> 8;
    const int r_ld   = tid >> 1;
    const int h_ld   = tid & 1;

    int m_tile = 0, n_tile = 0;
    fp8_tile_order(m_tile, n_tile);
    const int m0 = m_tile * 128;
    int n0 = 0, N = 0;
    float * Y = nullptr;
    const block_q4_K * w_row = nullptr;
    if constexpr (GATE_UP) {
        n0 = n_tile * 64;
        N = N_gu;
        if (n0 >= N || m0 >= M) return;
        const int gn = n0 + (r_ld & 63);
        if (gn < N) w_row = ((r_ld < 64) ? Wg : Wu) + static_cast<size_t>(gn) * n_sb_k;
    } else {
        int s = 0;
        while (s + 1 < segs.n_segs && n_tile >= segs.tile_end[s]) ++s;
        const int t0 = (s == 0) ? 0 : segs.tile_end[s - 1];
        n0 = (n_tile - t0) * 128;
        N = segs.N[s];
        Y = segs.Y[s];
        if (n0 >= N || m0 >= M) return;
        const int gn = n0 + r_ld;
        if (gn < N) w_row = static_cast<const block_q4_K *>(segs.W[s]) + static_cast<size_t>(gn) * n_sb_k;
    }
    const bool m_ok = (m0 + r_ld < M);
    const Fp8Tile256 * x_tbase = X_tiles + static_cast<size_t>(m_tile) * n_sb_k;

    const int r_ld_swz = (r_ld >> 1) & 3;
    const int c_lo_off = (h_ld ^ r_ld_swz) * 16;
    const int c_hi_off = ((2 + h_ld) ^ r_ld_swz) * 16;
    const int r_rd_swz = (lane_i >> 1) & 3;
    const int b_row0 = GATE_UP ? (wn * 16 + lane_i) : (wn * 32 + lane_i);
    const int b_row1 = GATE_UP ? (64 + wn * 16 + lane_i) : (wn * 32 + 16 + lane_i);

    floatx8_t acc[4][2];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni] = floatx8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    auto store_stage = [&](int buf, const uint4 & hdr, int p4, float inv_ws, const uint4 & qv,
                           const uint4 & xl, const uint4 & xh) __attribute__((always_inline)) {
        float d0, m0f, d1, m1f;
        q4k_pair_scales_f32(hdr, p4, d0, m0f, d1, m1f);
        uint4 wl, wh;
        q4k_pair_to_fp8(qv, d0, m0f, d1, m1f, inv_ws, wl, wh);
        *reinterpret_cast<uint4 *>(&smem.g.w[buf][r_ld][c_lo_off]) = wl;
        *reinterpret_cast<uint4 *>(&smem.g.w[buf][r_ld][c_hi_off]) = wh;
        *reinterpret_cast<uint4 *>(&smem.g.x[buf][r_ld][c_lo_off]) = xl;
        *reinterpret_cast<uint4 *>(&smem.g.x[buf][r_ld][c_hi_off]) = xh;
    };

    auto run_stage = [&](int buf, floatx8_t (&part)[4][2]) __attribute__((always_inline)) {
        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            const int k_off = (kh ^ r_rd_swz) * 16 + lane_h * 8;
            int32x2_mg a_f[4], b_f[2];
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) a_f[mi] = load_fp8x8_lds_mg(&smem.g.x[buf][wm * 64 + mi * 16 + lane_i][k_off]);
            b_f[0] = load_fp8x8_lds_mg(&smem.g.w[buf][b_row0][k_off]);
            b_f[1] = load_fp8x8_lds_mg(&smem.g.w[buf][b_row1][k_off]);
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                part[mi][0] = wmma_f32_16x16x16_fp8_mg(a_f[mi], b_f[0], part[mi][0]);
                part[mi][1] = wmma_f32_16x16x16_fp8_mg(a_f[mi], b_f[1], part[mi][1]);
            }
        }
    };

    // Prologue: superblock 0, stage 0.
    uint4 hdr = w_row ? *reinterpret_cast<const uint4 *>(&w_row[0]) : make_uint4(0, 0, 0, 0);
    float w_amax = q4k_superblock_amax(hdr);
    float inv_ws = fp8_inv_scale(w_amax);
    if (h_ld == 0) {
        w_sc_sh[0][r_ld] = fp8_scale(w_amax);
        x_sc_sh[0][r_ld] = m_ok ? x_tbase[0].sc[r_ld] : 0.0f;
    }
    {
        const uint4 qv = w_row ? load_u128_unaligned(w_row[0].qs + h_ld * 16) : make_uint4(0, 0, 0, 0);
        const uint4 xl = m_ok ? *reinterpret_cast<const uint4 *>(&x_tbase[0].q[0][r_ld][h_ld * 16]) : make_uint4(0, 0, 0, 0);
        const uint4 xh = m_ok ? *reinterpret_cast<const uint4 *>(&x_tbase[0].q[0][r_ld][32 + h_ld * 16]) : make_uint4(0, 0, 0, 0);
        store_stage(0, hdr, 0, inv_ws, qv, xl, xh);
    }
    lds_barrier_mg();

    #pragma nounroll
    for (int ib = 0; ib < n_sb_k; ++ib) {
        const int sbuf = ib & 1;
        floatx8_t part[4][2];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni)
                part[mi][ni] = floatx8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        #pragma nounroll
        for (int p4 = 0; p4 < 4; ++p4) {
            const int buf = p4 & 1;
            const bool last_p = (p4 == 3);
            const int nib = last_p ? (ib + 1) : ib;
            const int np4 = last_p ? 0 : (p4 + 1);
            const bool has_next = (nib < n_sb_k);

            uint4 nxl = make_uint4(0, 0, 0, 0), nxh = make_uint4(0, 0, 0, 0);
            uint4 nhdr = hdr, nqv = make_uint4(0, 0, 0, 0);
            float nxsc = 0.0f;
            if (has_next) {
                if (m_ok) {
                    const Fp8Tile256 & xt = x_tbase[nib];
                    nxl = *reinterpret_cast<const uint4 *>(&xt.q[np4][r_ld][h_ld * 16]);
                    nxh = *reinterpret_cast<const uint4 *>(&xt.q[np4][r_ld][32 + h_ld * 16]);
                    if (last_p && h_ld == 0) nxsc = xt.sc[r_ld];
                }
                if (w_row) {
                    if (last_p) nhdr = *reinterpret_cast<const uint4 *>(&w_row[nib]);
                    nqv = load_u128_unaligned(w_row[nib].qs + np4 * 32 + h_ld * 16);
                }
            }
            run_stage(buf, part);
            if (has_next) {
                if (last_p) {
                    hdr = nhdr;
                    w_amax = q4k_superblock_amax(hdr);
                    inv_ws = fp8_inv_scale(w_amax);
                    if (h_ld == 0) {
                        w_sc_sh[sbuf ^ 1][r_ld] = fp8_scale(w_amax);
                        x_sc_sh[sbuf ^ 1][r_ld] = nxsc;
                    }
                }
                store_stage(buf ^ 1, hdr, np4, inv_ws, nqv, nxl, nxh);
                lds_barrier_mg();
            }
        }
        // One rescale per 256 K: scale = W row scale (per lane column) x X row scale.
        const float ws0 = w_sc_sh[sbuf][b_row0];
        const float ws1 = w_sc_sh[sbuf][b_row1];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int mb = wm * 64 + mi * 16 + lane_h * 8;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const float xs = x_sc_sh[sbuf][mb + l];
                acc[mi][0][l] += part[mi][0][l] * (ws0 * xs);
                acc[mi][1][l] += part[mi][1][l] * (ws1 * xs);
            }
        }
    }

    if constexpr (GATE_UP) {
        lds_barrier_mg(); // every wave is done with the stage buffers the epilogue overwrites
        const int lc = wn * 16 + lane_i;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int r_in = wm * 64 + mi * 16 + lane_h * 8;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const float g = acc[mi][0][l];
                const float u = acc[mi][1][l];
                smem.h[r_in + l][lc] = (g / (1.0f + __expf(-g))) * u;
            }
        }
        lds_barrier_mg();
        // Wave wid quantizes rows [16 wid, 16 wid + 16): lane = 2 columns, one scale per row and 64 columns.
        Fp8Tile64 & dst = H_out[static_cast<size_t>(m_tile) * (N >> 6) + n_tile];
        #pragma unroll 4
        for (int ri = 0; ri < 16; ++ri) {
            const int r = wid * 16 + ri;
            if (m0 + r >= M) break;
            const float v0 = smem.h[r][lane * 2 + 0];
            const float v1 = smem.h[r][lane * 2 + 1];
            const float a = warp_max32(fmaxf(fabsf(v0), fabsf(v1)));
            const float isc = fp8_inv_scale(a);
            *reinterpret_cast<uint16_t *>(&dst.q[r][lane * 2]) = static_cast<uint16_t>(fp8_pack_lo(v0 * isc, v1 * isc));
            if (lane == 0) dst.sc[r] = fp8_scale(a);
        }
    } else {
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int col_n = n0 + wn * 32 + ni * 16 + lane_i;
            if (col_n >= N) continue;
            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int mb = m0 + wm * 64 + mi * 16 + lane_h * 8;
                #pragma unroll
                for (int l = 0; l < 8; ++l)
                    if (mb + l < M) Y[static_cast<size_t>(mb + l) * N + col_n] = acc[mi][ni][l];
            }
        }
    }
}

// 64-blocked X (ffn_down over the gate/up kernel's Fp8Tile64 output): W and X scales per 64-K stage.
__global__ __launch_bounds__(256) void k_gemm_fp8_b64_mg(
    const block_q4_K * __restrict__ W,
    const Fp8Tile64 * __restrict__ X_tiles,
    float * __restrict__ Y,
    int32_t M,
    int32_t N,
    int32_t K) {
    __shared__ alignas(16) uint8_t x_sh[2][128][64];
    __shared__ alignas(16) uint8_t w_sh[2][128][64];
    __shared__ float x_sc_sh[2][128];
    __shared__ float w_sc_sh[2][128];

    const int tid    = threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int lane_i = lane & 15;
    const int lane_h = lane >> 4;
    const int wm     = wid >> 2;
    const int wn     = wid & 3;

    int m_tile = 0, n_tile = 0;
    fp8_tile_order(m_tile, n_tile);
    const int m0 = m_tile * 128;
    const int n0 = n_tile * 128;
    if (m0 >= M || n0 >= N) return;

    const int n_sb_k  = K >> 8;
    const int n_pairs = n_sb_k * 4;
    const int r_ld    = tid >> 1;
    const int h_ld    = tid & 1;
    const int gn      = n0 + r_ld;
    const block_q4_K * w_row = (gn < N) ? (W + static_cast<size_t>(gn) * n_sb_k) : nullptr;
    const bool m_ok = (m0 + r_ld < M);
    const Fp8Tile64 * x_tbase = X_tiles + static_cast<size_t>(m_tile) * n_pairs;

    const int r_ld_swz = (r_ld >> 1) & 3;
    const int c_lo_off = (h_ld ^ r_ld_swz) * 16;
    const int c_hi_off = ((2 + h_ld) ^ r_ld_swz) * 16;
    const int r_rd_swz = (lane_i >> 1) & 3;
    const int b_row0   = wn * 32 + lane_i;
    const int b_row1   = wn * 32 + 16 + lane_i;

    floatx8_t acc[4][2];
    #pragma unroll
    for (int mi = 0; mi < 4; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 2; ++ni)
            acc[mi][ni] = floatx8_t{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    auto load_x = [&](int p_idx, uint4 & xl, uint4 & xh, float & xsc) __attribute__((always_inline)) {
        if (m_ok) {
            const Fp8Tile64 & xt = x_tbase[p_idx];
            xl = *reinterpret_cast<const uint4 *>(&xt.q[r_ld][h_ld * 16]);
            xh = *reinterpret_cast<const uint4 *>(&xt.q[r_ld][32 + h_ld * 16]);
            xsc = (h_ld == 0) ? xt.sc[r_ld] : 0.0f;
        } else {
            xl = make_uint4(0, 0, 0, 0);
            xh = make_uint4(0, 0, 0, 0);
            xsc = 0.0f;
        }
    };

    auto store_stage = [&](int buf, const uint4 & hdr, int p4, const uint4 & qv, const uint4 & xl, const uint4 & xh,
                           float xsc) __attribute__((always_inline)) {
        float d0, m0f, d1, m1f;
        q4k_pair_scales_f32(hdr, p4, d0, m0f, d1, m1f);
        const float w_amax = fmaxf(fmaxf(m0f, 15.0f * d0 - m0f), fmaxf(m1f, 15.0f * d1 - m1f));
        const float inv_ws = fp8_inv_scale(w_amax);
        uint4 wl, wh;
        q4k_pair_to_fp8(qv, d0, m0f, d1, m1f, inv_ws, wl, wh);
        *reinterpret_cast<uint4 *>(&w_sh[buf][r_ld][c_lo_off]) = wl;
        *reinterpret_cast<uint4 *>(&w_sh[buf][r_ld][c_hi_off]) = wh;
        *reinterpret_cast<uint4 *>(&x_sh[buf][r_ld][c_lo_off]) = xl;
        *reinterpret_cast<uint4 *>(&x_sh[buf][r_ld][c_hi_off]) = xh;
        if (h_ld == 0) {
            x_sc_sh[buf][r_ld] = xsc;
            w_sc_sh[buf][r_ld] = fp8_scale(w_amax);
        }
    };

    auto run_stage = [&](int buf) __attribute__((always_inline)) {
        const float ws0 = w_sc_sh[buf][b_row0];
        const float ws1 = w_sc_sh[buf][b_row1];
        int32x2_mg b0[4], b1[4];
        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            const int k_off = (kh ^ r_rd_swz) * 16 + lane_h * 8;
            b0[kh] = load_fp8x8_lds_mg(&w_sh[buf][b_row0][k_off]);
            b1[kh] = load_fp8x8_lds_mg(&w_sh[buf][b_row1][k_off]);
        }
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int rm = wm * 64 + mi * 16 + lane_i;
            const int mb = wm * 64 + mi * 16 + lane_h * 8;
            floatx8_t p0 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            floatx8_t p1 = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
            #pragma unroll
            for (int kh = 0; kh < 4; ++kh) {
                const int k_off = (kh ^ r_rd_swz) * 16 + lane_h * 8;
                const int32x2_mg a = load_fp8x8_lds_mg(&x_sh[buf][rm][k_off]);
                p0 = wmma_f32_16x16x16_fp8_mg(a, b0[kh], p0);
                p1 = wmma_f32_16x16x16_fp8_mg(a, b1[kh], p1);
            }
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const float xs = x_sc_sh[buf][mb + l];
                acc[mi][0][l] += p0[l] * (ws0 * xs);
                acc[mi][1][l] += p1[l] * (ws1 * xs);
            }
        }
    };

    uint4 hdr = w_row ? *reinterpret_cast<const uint4 *>(&w_row[0]) : make_uint4(0, 0, 0, 0);
    {
        const uint4 qv = w_row ? load_u128_unaligned(w_row[0].qs + h_ld * 16) : make_uint4(0, 0, 0, 0);
        uint4 xl, xh;
        float xsc;
        load_x(0, xl, xh, xsc);
        store_stage(0, hdr, 0, qv, xl, xh, xsc);
    }
    lds_barrier_mg();

    #pragma nounroll
    for (int p_idx = 0; p_idx < n_pairs; ++p_idx) {
        const int buf = p_idx & 1;
        const int np  = p_idx + 1;
        uint4 nxl = make_uint4(0, 0, 0, 0), nxh = make_uint4(0, 0, 0, 0);
        uint4 nhdr = hdr, nqv = make_uint4(0, 0, 0, 0);
        float nxsc = 0.0f;
        if (np < n_pairs) {
            load_x(np, nxl, nxh, nxsc);
            const int nib = np >> 2, np4 = np & 3;
            if (w_row) {
                if (np4 == 0) nhdr = *reinterpret_cast<const uint4 *>(&w_row[nib]);
                nqv = load_u128_unaligned(w_row[nib].qs + np4 * 32 + h_ld * 16);
            }
        }
        run_stage(buf);
        if (np < n_pairs) {
            hdr = nhdr;
            store_stage(buf ^ 1, hdr, np & 3, nqv, nxl, nxh, nxsc);
            lds_barrier_mg();
        }
    }

    #pragma unroll
    for (int ni = 0; ni < 2; ++ni) {
        const int col_n = n0 + wn * 32 + ni * 16 + lane_i;
        if (col_n >= N) continue;
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int mb = m0 + wm * 64 + mi * 16 + lane_h * 8;
            #pragma unroll
            for (int l = 0; l < 8; ++l)
                if (mb + l < M) Y[static_cast<size_t>(mb + l) * N + col_n] = acc[mi][ni][l];
        }
    }
}

bool launch_gemm_fp8_q4k_multi(
    hipStream_t stream,
    const Q4KGemmSeg * segs,
    int32_t n_segs,
    const Fp8Tile256 * X,
    int32_t M,
    int32_t K) {
    if (n_segs < 1 || n_segs > Q4KGemmSegs::kMax || !X || M <= 0 || K <= 0 || (K & 255) != 0) return false;
    Q4KGemmSegs p{};
    int32_t tiles = 0;
    for (int32_t s = 0; s < n_segs; ++s) {
        if (!segs[s].W || !segs[s].Y || segs[s].N <= 0) return false;
        p.W[s] = segs[s].W;
        p.Y[s] = segs[s].Y;
        p.N[s] = segs[s].N;
        tiles += (segs[s].N + 127) / 128;
        p.tile_end[s] = tiles;
    }
    p.n_segs = n_segs;
    k_gemm_fp8_b256_mg<false><<<dim3(tiles, (M + 127) / 128), dim3(256), 0, stream>>>(
        p, nullptr, nullptr, nullptr, 0, X, M, K);
    return true;
}

bool launch_gemm_fp8_q4k_gate_up_swiglu(
    hipStream_t stream,
    const void * W_gate_q4k,
    const void * W_up_q4k,
    const Fp8Tile256 * X,
    Fp8Tile64 * H,
    int32_t M,
    int32_t N,
    int32_t K) {
    if (!W_gate_q4k || !W_up_q4k || !X || !H || M <= 0 || N <= 0 || (N & 63) != 0 || K <= 0 || (K & 255) != 0)
        return false;
    k_gemm_fp8_b256_mg<true><<<dim3(N / 64, (M + 127) / 128), dim3(256), 0, stream>>>(
        Q4KGemmSegs{}, static_cast<const block_q4_K *>(W_gate_q4k), static_cast<const block_q4_K *>(W_up_q4k),
        H, N, X, M, K);
    return true;
}

bool launch_gemm_fp8_q4k_b64(
    hipStream_t stream,
    const void * W_q4k,
    const Fp8Tile64 * X,
    float * Y,
    int32_t M,
    int32_t N,
    int32_t K) {
    if (!W_q4k || !X || !Y || M <= 0 || N <= 0 || K <= 0 || (K & 255) != 0) return false;
    k_gemm_fp8_b64_mg<<<dim3((N + 127) / 128, (M + 127) / 128), dim3(256), 0, stream>>>(
        static_cast<const block_q4_K *>(W_q4k), X, Y, M, N, K);
    return true;
}


#include "dflash_kernels.inl"

} // namespace mg
