#include "kernels.hpp"
#include "dense_ext.hpp"
#include "../gemma4/kernels_blocks.hpp"
#include <rdna4/runtime/decoder_desc.hpp>

#include <cmath>
#include <stdexcept>

namespace gd {
namespace {

using g4::block_q8_1;

__device__ __forceinline__ float wave_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}
__device__ __forceinline__ float wave_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o, 32));
    return v;
}
// Block-wide sum for blockDim <= 256 (8 waves); every thread gets the result.
__device__ __forceinline__ float block_sum(float v) {
    __shared__ float part[8];
    v = wave_sum(v);
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = (blockDim.x + 31) >> 5;
    __syncthreads();
    if (lane == 0) part[w] = v;
    __syncthreads();
    float t = 0.0f;
    for (int i = 0; i < nw; ++i) t += part[i];
    return t;
}
__device__ __forceinline__ uint16_t to_f16(float v) { return __builtin_bit_cast(uint16_t, static_cast<_Float16>(v)); }
__device__ __forceinline__ float from_f16(uint16_t v) { return static_cast<float>(__builtin_bit_cast(_Float16, v)); }

// One wave quantizes its 32 values into a g4 block_q8_1 (same math as g4 wave32_store_q8_1).
__device__ __forceinline__ void wave_store_q8(float v, block_q8_1 & out) {
    const int lane = threadIdx.x & 31;
    const float d = wave_max(fabsf(v)) / 127.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    const int q = max(-127, min(127, __float2int_rn(v * id)));
    out.qs[lane] = static_cast<int8_t>(q);
    const float sq = wave_sum(static_cast<float>(q));
    if (lane == 0) { out.d = d; out.s = d * sq; }
}

// ---------------------------------------------------------------------------------------------
__global__ __launch_bounds__(256) void k_embed_rows(QType type, const uint8_t * rows, size_t row_bytes,
                                                    const int32_t * idx, float * x, int32_t dim) {
    const int m = blockIdx.x;
    const uint8_t * r = rows + static_cast<size_t>(idx[m]) * row_bytes;
    float * xr = x + static_cast<size_t>(m) * dim;
    const int be = rdna4::kernels::block_elems(type), nb = dim / be;
    for (int b = threadIdx.x; b < nb; b += blockDim.x) {
        float * o = xr + b * be;
        switch (type) {
        case QType::Q4_0: g4::dequant_block_q4_0(reinterpret_cast<const g4::block_q4_0 *>(r)[b], o); break;
        case QType::Q8_0: g4::dequant_block_q8_0(reinterpret_cast<const g4::block_q8_0 *>(r)[b], o); break;
        case QType::Q4_K: g4::dequant_block_q4_K(reinterpret_cast<const g4::block_q4_K *>(r)[b], o); break;
        case QType::Q5_K: g4::dequant_block_q5_K(reinterpret_cast<const g4::block_q5_K *>(r)[b], o); break;
        case QType::Q6_K: g4::dequant_block_q6_K(reinterpret_cast<const g4::block_q6_K *>(r)[b], o); break;
        case QType::F16: o[0] = from_f16(reinterpret_cast<const uint16_t *>(r)[b]); break;
        case QType::F32: o[0] = reinterpret_cast<const float *>(r)[b]; break;
        default: o[0] = NAN; break;
        }
    }
}

__global__ __launch_bounds__(256) void k_add_rms_norm(float * x, const float * proj, const float * w,
                                                      float * y_f32, block_q8_1 * y_q8, uint16_t * y_f16,
                                                      int32_t dim, float eps) {
    const int m = blockIdx.x, wave = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x >> 5;
    const int nb = dim >> 5;
    float * xr = x + static_cast<size_t>(m) * dim;
    const float * pr = proj ? proj + static_cast<size_t>(m) * dim : nullptr;
    float ss = 0.0f;
    for (int c = wave; c < nb; c += nw) {
        const int i = c * 32 + lane;
        float v = xr[i];
        if (pr) { v += pr[i]; xr[i] = v; }
        ss += v * v;
    }
    const float inv = rsqrtf(block_sum(ss) / static_cast<float>(dim) + eps);
    const size_t row = static_cast<size_t>(m) * dim;
    for (int c = wave; c < nb; c += nw) {
        const int i = c * 32 + lane;
        const float v = xr[i] * inv * w[i];
        if (y_f32) y_f32[row + i] = v;
        if (y_f16) y_f16[row + i] = to_f16(v);
        if (y_q8) wave_store_q8(v, y_q8[static_cast<size_t>(m) * nb + c]);
    }
}

__global__ __launch_bounds__(128) void k_qkv_rope_store(QkvArgs a) {
    __shared__ float sh[128];
    const int m = blockIdx.x, t = threadIdx.x, D = a.head_dim;
    const bool isq = static_cast<int>(blockIdx.y) < a.nq;
    const int h = isq ? blockIdx.y : blockIdx.y - a.nq;
    const size_t off = (static_cast<size_t>(m) * (isq ? a.nq : a.nkv) + h) * D + t;
    float val = isq ? a.q[off] : a.k[off];
    const float * bias = isq ? a.q_bias : a.k_bias;
    if (bias) val += bias[h * D + t];
    const float * nw = isq ? a.q_norm : a.k_norm;
    if (nw) val = val * rsqrtf(block_sum(val * val) / static_cast<float>(D) + a.eps) * nw[t];
    sh[t] = val;
    __syncthreads();
    const int pos = a.positions[m];
    if (t < a.rope_dim) {
        const auto r = rdna4::runtime::rope_lane(t, a.rope_dim, a.neox);
        float theta = static_cast<float>(pos) * powf(a.freq_base, -2.0f * static_cast<float>(r.i) / a.rope_dim);
        if (a.rope_freqs) theta /= a.rope_freqs[r.i];
        theta *= a.freq_scale;
        const float c = cosf(theta), s = sinf(theta);
        val = r.first ? sh[t] * c - sh[r.partner] * s : sh[t] * c + sh[r.partner] * s;
    }
    if (isq) {
        a.q[off] = val;
        return;
    }
    const size_t cell = (static_cast<size_t>(h) * a.cap + pos) * D + t;
    a.k_cache[cell] = to_f16(val);
    a.v_cache[cell] = to_f16(a.v[off] + (a.v_bias ? a.v_bias[h * D + t] : 0.0f));
}

// Online-softmax attention for one (head, split, row): 4 waves stride the keys, lanes hold D/32 dims.
template <int D>
__global__ __launch_bounds__(128) void k_attn(AttnArgs a, float * partial, int32_t n_splits) {
    constexpr int E = D / 32;
    __shared__ float s_m[4], s_l[4], s_acc[4][D];
    const int h = blockIdx.x, split = blockIdx.y, m = blockIdx.z;
    const int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int pos = a.positions[m];
    const int kv_len = pos + 1, kv_start = attn_window_start(pos, a.window);
    const int chunk = (kv_len - kv_start + n_splits - 1) / n_splits;
    const int j0 = kv_start + split * chunk, j1 = min(kv_len, j0 + chunk);
    const int kvh = (a.q_head_start + h) / a.group - a.kv_head_start;
    const float scale = rsqrtf(static_cast<float>(D));
    const float * qr = a.q + (static_cast<size_t>(m) * a.nq + h) * D;
    float qv[E], acc[E];
    for (int e = 0; e < E; ++e) { qv[e] = qr[lane + 32 * e] * scale; acc[e] = 0.0f; }
    const uint16_t * K = a.k_cache + static_cast<size_t>(kvh) * a.cap * D;
    const uint16_t * V = a.v_cache + static_cast<size_t>(kvh) * a.cap * D;
    float mx = -INFINITY, l = 0.0f;
    for (int j = j0 + wave; j < j1; j += 4) {
        const uint16_t * kr = K + static_cast<size_t>(j) * D;
        const uint16_t * vr = V + static_cast<size_t>(j) * D;
        float dot = 0.0f;
        for (int e = 0; e < E; ++e) dot += qv[e] * from_f16(kr[lane + 32 * e]);
        dot = wave_sum(dot);
        const float mn = fmaxf(mx, dot), corr = __expf(mx - mn), p = __expf(dot - mn);
        l = l * corr + p;
        for (int e = 0; e < E; ++e) acc[e] = acc[e] * corr + p * from_f16(vr[lane + 32 * e]);
        mx = mn;
    }
    if (lane == 0) { s_m[wave] = mx; s_l[wave] = l; }
    for (int e = 0; e < E; ++e) s_acc[wave][lane + 32 * e] = acc[e];
    __syncthreads();
    const int t = threadIdx.x;
    if (t >= D) return;
    float M = -INFINITY;
    for (int w = 0; w < 4; ++w) M = fmaxf(M, s_m[w]);
    float L = 0.0f, A = 0.0f;
    for (int w = 0; w < 4; ++w) {
        const float f = s_m[w] == -INFINITY ? 0.0f : __expf(s_m[w] - M);
        L += s_l[w] * f;
        A += s_acc[w][t] * f;
    }
    if (partial) {
        float * p = partial + (static_cast<size_t>(split) * a.nq + h) * (D + 2);
        p[t] = A;
        if (t == 0) { p[D] = M; p[D + 1] = L; }
        return;
    }
    const size_t o = (static_cast<size_t>(m) * a.nq + h) * D + t;
    const float v = L > 0.0f ? A / L : 0.0f;
    a.out_f32[o] = v;
    if (a.out_f16) a.out_f16[o] = to_f16(v);
}

template <int D>
__global__ __launch_bounds__(D) void k_attn_merge(AttnArgs a, const float * partial, int32_t n_splits) {
    const int h = blockIdx.x, t = threadIdx.x;
    float M = -INFINITY;
    for (int s = 0; s < n_splits; ++s) M = fmaxf(M, partial[(static_cast<size_t>(s) * a.nq + h) * (D + 2) + D]);
    float L = 0.0f, A = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float * p = partial + (static_cast<size_t>(s) * a.nq + h) * (D + 2);
        const float f = p[D] == -INFINITY ? 0.0f : __expf(p[D] - M);
        L += p[D + 1] * f;
        A += p[t] * f;
    }
    const float v = L > 0.0f ? A / L : 0.0f;
    a.out_f32[h * D + t] = v;
    if (a.out_q8) wave_store_q8(v, a.out_q8[h * (D / 32) + (t >> 5)]);
}

__global__ __launch_bounds__(256) void k_swiglu(const float * gate, const float * up, float * h_f32,
                                                block_q8_1 * h_q8, uint16_t * h_f16, int32_t n) {
    const int nb = n >> 5, c = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5), m = blockIdx.y;
    if (c >= nb) return;
    const size_t i = static_cast<size_t>(m) * n + c * 32 + (threadIdx.x & 31);
    const float g = gate[i], v = g / (1.0f + __expf(-g)) * up[i];
    if (h_f32) h_f32[i] = v;
    if (h_f16) h_f16[i] = to_f16(v);
    if (h_q8) wave_store_q8(v, h_q8[static_cast<size_t>(m) * nb + c]);
}

// Higher value wins; ties go to the lower id; ids < 0 are empty.
__device__ __forceinline__ void better(float & bv, int & bi, float v, int i) {
    if (i >= 0 && (bi < 0 || v > bv || (v == bv && i < bi))) { bv = v; bi = i; }
}

__global__ __launch_bounds__(256) void k_argmax_partial(const float * x, int32_t n, ArgmaxScratch * s) {
    __shared__ float sv[256];
    __shared__ int si[256], sb[256];
    float bv = -INFINITY;
    int bi = -1, bad = 0;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float v = x[i];
        if (!isfinite(v)) { bad = 1; continue; }
        better(bv, bi, v, i);
    }
    sv[threadIdx.x] = bv; si[threadIdx.x] = bi; sb[threadIdx.x] = bad;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) {
            float v = sv[threadIdx.x];
            int i = si[threadIdx.x];
            better(v, i, sv[threadIdx.x + o], si[threadIdx.x + o]);
            sv[threadIdx.x] = v; si[threadIdx.x] = i;
            sb[threadIdx.x] |= sb[threadIdx.x + o];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { s->val[blockIdx.x] = sv[0]; s->id[blockIdx.x] = si[0]; s->bad[blockIdx.x] = sb[0]; }
}

__global__ __launch_bounds__(32) void k_argmax_final(const ArgmaxScratch * s, int32_t offset,
                                                     rdna4::runtime::SingleTransferDecodeOut * out) {
    if (threadIdx.x != 0) return;
    float bv = -INFINITY;
    int bi = -1, bad = 0;
    for (int b = 0; b < ArgmaxScratch::kBlocks; ++b) { better(bv, bi, s->val[b], s->id[b]); bad |= s->bad[b]; }
    out->argmax_id = bi < 0 ? -1 : bi + offset;
    out->argmax_val = bv;
    out->nonfinite = bad;
}

} // namespace

void launch_embed_rows(hipStream_t s, QType type, const void * rows, size_t row_bytes, const int32_t * idx,
                       float * x, int32_t M, int32_t dim) {
    if (M > 0 && (rdna4::kernels::slices_only(type) || type == QType::IQ4_XS))
        g4::launch_block_embed(s, static_cast<g4::GGMLType>(type), rows, 0, 0x7fffffff, dim, idx, M, 1.0f, x);
    else if (M > 0) k_embed_rows<<<M, 256, 0, s>>>(type, static_cast<const uint8_t *>(rows), row_bytes, idx, x, dim);
}

void launch_add_rms_norm(hipStream_t s, float * x, const float * proj, const float * w, float * y_f32,
                         block_q8_1 * y_q8, uint16_t * y_f16, int32_t M, int32_t dim, float eps) {
    if (M > 0) k_add_rms_norm<<<M, 256, 0, s>>>(x, proj, w, y_f32, y_q8, y_f16, dim, eps);
}

void launch_qkv_rope_store(hipStream_t s, const QkvArgs & a) {
    if (a.head_dim != 64 && a.head_dim != 128) throw std::invalid_argument("generic-dense: head_dim must be 64 or 128");
    if (a.M > 0) k_qkv_rope_store<<<dim3(a.M, a.nq + a.nkv), a.head_dim, 0, s>>>(a);
}

void launch_flash_decode(hipStream_t s, const AttnArgs & a, float * partial, int32_t n_splits) {
    const dim3 grid(a.nq, n_splits, 1);
    if (a.head_dim == 128) {
        k_attn<128><<<grid, 128, 0, s>>>(a, partial, n_splits);
        k_attn_merge<128><<<a.nq, 128, 0, s>>>(a, partial, n_splits);
    } else {
        k_attn<64><<<grid, 128, 0, s>>>(a, partial, n_splits);
        k_attn_merge<64><<<a.nq, 64, 0, s>>>(a, partial, n_splits);
    }
}

void launch_flash_prefill(hipStream_t s, const AttnArgs & a) {
    const dim3 grid(a.nq, 1, a.M);
    if (a.head_dim == 128) k_attn<128><<<grid, 128, 0, s>>>(a, nullptr, 1);
    else k_attn<64><<<grid, 128, 0, s>>>(a, nullptr, 1);
}

void launch_swiglu(hipStream_t s, const float * gate, const float * up, float * h_f32, block_q8_1 * h_q8,
                   uint16_t * h_f16, int32_t M, int32_t n) {
    const int nb = n >> 5;
    if (M > 0 && nb > 0) k_swiglu<<<dim3((nb + 7) / 8, M), 256, 0, s>>>(gate, up, h_f32, h_q8, h_f16, n);
}

void launch_argmax(hipStream_t s, const float * logits, int32_t n, int32_t vocab_offset, ArgmaxScratch * scratch,
                   rdna4::runtime::SingleTransferDecodeOut * out) {
    k_argmax_partial<<<ArgmaxScratch::kBlocks, 256, 0, s>>>(logits, n, scratch);
    k_argmax_final<<<1, 32, 0, s>>>(scratch, vocab_offset, out);
}

} // namespace gd
