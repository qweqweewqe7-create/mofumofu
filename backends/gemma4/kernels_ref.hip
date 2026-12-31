#include "kernels_blocks.hpp"
#include "kernels_ref.hpp"

#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

namespace g4 {

namespace {

constexpr int kWaveSize = 32; // RDNA 4 (gfx1200 / gfx1201) wave32

__device__ __forceinline__ float warp_reduce_sum(float v) {
    for (int offset = kWaveSize / 2; offset > 0; offset >>= 1) {
        v += __shfl_down(v, offset, kWaveSize);
    }
    return v;
}

__device__ __forceinline__ float block_reduce_sum(float v, float * smem) {
    const int lane = threadIdx.x & (kWaveSize - 1);
    const int wid  = threadIdx.x / kWaveSize;
    v = warp_reduce_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    const int n_warps = (blockDim.x + kWaveSize - 1) / kWaveSize;
    float total = (threadIdx.x < n_warps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) total = warp_reduce_sum(total);
    if (threadIdx.x == 0) smem[0] = total;
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float gelu_tanh_f32(float x) {
    constexpr float kSqrt2OverPi = 0.79788456080286535587989211986876f;
    constexpr float kCoef        = 0.044715f;
    return 0.5f * x * (1.0f + tanhf(kSqrt2OverPi * x * (1.0f + kCoef * x * x)));
}

// Compute dot product of one quantized block with FP32 activations X
__device__ __forceinline__ float dot_q4_0(const block_q4_0 & b, const float * x) {
    const float d = fp16_to_fp32(b.d);
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int q0 = (b.qs[j] & 0x0F) - 8;
        const int q1 = (b.qs[j] >> 4) - 8;
        acc += (float)q0 * x[j] + (float)q1 * x[j + 16];
    }
    return acc * d;
}

__device__ __forceinline__ float dot_q8_0(const block_q8_0 & b, const float * x) {
    const float d = fp16_to_fp32(b.d);
    float acc = 0.0f;
    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        acc += (float)b.qs[j] * x[j];
    }
    return acc * d;
}

__device__ __forceinline__ float dot_q4_K(const block_q4_K & b, const float * x) {
    const float d    = fp16_to_fp32(b.d);
    const float dmin = fp16_to_fp32(b.dmin);
    const uint8_t * q = b.qs;
    float sum = 0.0f;
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc, m;
        get_scale_min_k4(is + 0, b.scales, sc, m);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        get_scale_min_k4(is + 1, b.scales, sc, m);
        const float d2 = d * (float)sc;
        const float m2 = dmin * (float)m;
        float s1 = 0.0f, x1 = 0.0f;
        float s2 = 0.0f, x2 = 0.0f;
        for (int l = 0; l < 32; ++l) {
            const float xv1 = x[j + l];
            const float xv2 = x[j + 32 + l];
            s1 += (float)(q[l] & 0xF) * xv1;
            x1 += xv1;
            s2 += (float)(q[l] >> 4) * xv2;
            x2 += xv2;
        }
        sum += d1 * s1 - m1 * x1 + d2 * s2 - m2 * x2;
        q += 32;
        is += 2;
    }
    return sum;
}

__device__ __forceinline__ float dot_q5_K(const block_q5_K & b, const float * x) {
    const float d    = fp16_to_fp32(b.d);
    const float dmin = fp16_to_fp32(b.dmin);
    const uint8_t * ql = b.qs;
    const uint8_t * qh = b.qh;
    float sum = 0.0f;
    int is = 0;
    uint8_t u1 = 1, u2 = 2;
    for (int j = 0; j < 256; j += 64) {
        uint8_t sc, m;
        get_scale_min_k4(is + 0, b.scales, sc, m);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        get_scale_min_k4(is + 1, b.scales, sc, m);
        const float d2 = d * (float)sc;
        const float m2 = dmin * (float)m;
        float s1 = 0.0f, x1 = 0.0f;
        float s2 = 0.0f, x2 = 0.0f;
        for (int l = 0; l < 32; ++l) {
            const float xv1 = x[j + l];
            const float xv2 = x[j + 32 + l];
            const int q1 = (ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0);
            const int q2 = (ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0);
            s1 += (float)q1 * xv1;
            x1 += xv1;
            s2 += (float)q2 * xv2;
            x2 += xv2;
        }
        sum += d1 * s1 - m1 * x1 + d2 * s2 - m2 * x2;
        ql += 32;
        is += 2;
        u1 <<= 2;
        u2 <<= 2;
    }
    return sum;
}

__device__ __forceinline__ float dot_q6_K(const block_q6_K & b, const float * x) {
    const float d = fp16_to_fp32(b.d);
    const uint8_t * ql = b.ql;
    const uint8_t * qh = b.qh;
    const int8_t  * sc = b.scales;
    float sum = 0.0f;
    for (int n = 0; n < 256; n += 128) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int8_t q1 = (int8_t)((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
            const int8_t q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
            const int8_t q3 = (int8_t)((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
            const int8_t q4 = (int8_t)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
            sum += (float)sc[is + 0] * (float)q1 * x[n + l +  0]
                 + (float)sc[is + 2] * (float)q2 * x[n + l + 32]
                 + (float)sc[is + 4] * (float)q3 * x[n + l + 64]
                 + (float)sc[is + 6] * (float)q4 * x[n + l + 96];
        }
        ql += 64;
        qh += 32;
        sc += 8;
    }
    return sum * d;
}

__global__ void k_embed_lookup(
    GGMLType wtype,
    const uint8_t * weight,
    int32_t vocab_start,
    int32_t vocab_count,
    int32_t n_embd,
    const int32_t * tokens,
    int32_t n_tokens,
    float scale,
    float * out) {
    const int t = blockIdx.x;
    if (t >= n_tokens) return;
    const int32_t tok = tokens[t];
    float * dst = out + (size_t)t * n_embd;

    if (tok < vocab_start || tok >= vocab_start + vocab_count) {
        for (int c = threadIdx.x; c < n_embd; c += blockDim.x) dst[c] = 0.0f;
        return;
    }

    const int32_t local_row = tok - vocab_start;
    const uint32_t bs = ggml_block_size(wtype);
    const uint32_t tb = ggml_type_bytes(wtype);
    const size_t row_bytes = (size_t)(n_embd / bs) * tb;
    const uint8_t * row_ptr = weight + (size_t)local_row * row_bytes;

    if (wtype == GGMLType::F32) {
        const float * p = (const float *)row_ptr;
        for (int c = threadIdx.x; c < n_embd; c += blockDim.x) dst[c] = p[c] * scale;
    } else if (wtype == GGMLType::F16) {
        const uint16_t * p = (const uint16_t *)row_ptr;
        for (int c = threadIdx.x; c < n_embd; c += blockDim.x) dst[c] = fp16_to_fp32(p[c]) * scale;
    } else if (wtype == GGMLType::BF16) {
        const uint16_t * p = (const uint16_t *)row_ptr;
        for (int c = threadIdx.x; c < n_embd; c += blockDim.x) dst[c] = bf16_to_fp32(p[c]) * scale;
    } else {
        // Block-quantized rows: one thread per block
        const int n_blocks = n_embd / (int)bs;
        for (int b = threadIdx.x; b < n_blocks; b += blockDim.x) {
            float tmp[256];
            if (wtype == GGMLType::Q4_0)      dequant_block_q4_0(((const block_q4_0 *)row_ptr)[b], tmp);
            else if (wtype == GGMLType::Q8_0) dequant_block_q8_0(((const block_q8_0 *)row_ptr)[b], tmp);
            else if (wtype == GGMLType::Q4_K) dequant_block_q4_K(((const block_q4_K *)row_ptr)[b], tmp);
            else if (wtype == GGMLType::Q5_K) dequant_block_q5_K(((const block_q5_K *)row_ptr)[b], tmp);
            else if (wtype == GGMLType::Q6_K) dequant_block_q6_K(((const block_q6_K *)row_ptr)[b], tmp);
            for (uint32_t k = 0; k < bs; ++k) dst[b * bs + k] = tmp[k] * scale;
        }
    }
}

__global__ void k_rms_norm(const float * x, const float * w, float * out, int32_t n_rows, int32_t dim, float eps) {
    __shared__ float smem[32];
    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const float * xr = x + (size_t)row * dim;
    float * yr = out + (size_t)row * dim;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        const float v = xr[i];
        ss += v * v;
    }
    const float mean_sq = block_reduce_sum(ss, smem) / (float)dim;
    const float inv_rms = rsqrtf(mean_sq + eps);

    if (w) {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) yr[i] = xr[i] * inv_rms * w[i];
    } else {
        for (int i = threadIdx.x; i < dim; i += blockDim.x) yr[i] = xr[i] * inv_rms;
    }
}

__global__ void k_rope_neox(
    const float * src,
    float * dst,
    const int32_t * positions,
    const float * rope_freqs,
    int32_t n_tokens,
    int32_t n_heads,
    int32_t head_dim,
    float freq_base) {
    const int half_d = head_dim / 2;
    const int j = threadIdx.x;
    const int h = blockIdx.x;
    const int t = blockIdx.y;
    if (t >= n_tokens || h >= n_heads || j >= half_d) return;

    const float pos = (float)positions[t];
    const float theta_scale = powf(freq_base, -2.0f / (float)head_dim);
    const float theta_base  = pos * powf(theta_scale, (float)j);
    const float ff          = rope_freqs ? rope_freqs[j] : 1.0f;
    const float angle       = (ff > 0.0f && ff < 1e20f) ? (theta_base / ff) : 0.0f;
    const float c = cosf(angle);
    const float s = sinf(angle);

    const size_t base = ((size_t)t * n_heads + h) * head_dim;
    const float x0 = src[base + j];
    const float x1 = src[base + j + half_d];
    dst[base + j]          = x0 * c - x1 * s;
    dst[base + j + half_d] = x0 * s + x1 * c;
}

__global__ void k_store_kv_q8_0(
    const float * src,
    int8_t * kv_qs,
    uint16_t * kv_d,
    const int32_t * positions,
    int32_t n_tokens,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t cache_capacity,
    bool is_swa_ring) {
    const int blocks_per_head = head_dim / 32;
    const int bidx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total_blocks = n_tokens * n_kv_heads * blocks_per_head;
    if (bidx >= total_blocks) return;

    const int b = bidx % blocks_per_head;
    const int tmp = bidx / blocks_per_head;
    const int h = tmp % n_kv_heads;
    const int t = tmp / n_kv_heads;

    const int32_t pos = positions[t];
    const int32_t slot_pos = is_swa_ring ? (pos % cache_capacity) : pos;
    if (slot_pos < 0 || slot_pos >= cache_capacity) return;

    const float * x = src + ((size_t)t * n_kv_heads + h) * head_dim + b * 32;
    block_q8_0 q8;
    quant_block_q8_0(x, q8);
    const size_t tok_idx = (size_t)h * cache_capacity + slot_pos;
    kv_d[tok_idx * blocks_per_head + b] = q8.d;
    int8_t * dst_q = kv_qs + tok_idx * head_dim + b * 32;
    for (int j = 0; j < 32; ++j) dst_q[j] = q8.qs[j];
}

// One wave32 computes one output element Y[m, n] by streaming across K in parallel.
__global__ void k_matmul_quant_ref(
    GGMLType wtype,
    const uint8_t * W,
    const float * X,
    float * Y,
    int32_t M,
    int32_t N,
    int32_t K) {
    const int warp_in_block = threadIdx.x / kWaveSize;
    const int lane          = threadIdx.x & (kWaveSize - 1);
    const int warps_per_blk = blockDim.x / kWaveSize;
    const int n = blockIdx.x * warps_per_blk + warp_in_block;
    const int m = blockIdx.y;
    if (m >= M || n >= N) return;

    const float * xm = X + (size_t)m * K;
    const uint32_t bs = ggml_block_size(wtype);
    const uint32_t tb = ggml_type_bytes(wtype);
    const size_t row_bytes = (size_t)(K / bs) * tb;
    const uint8_t * wn = W + (size_t)n * row_bytes;

    float acc = 0.0f;
    if (wtype == GGMLType::F32) {
        const float * p = (const float *)wn;
        for (int k = lane; k < K; k += kWaveSize) acc += p[k] * xm[k];
    } else if (wtype == GGMLType::F16) {
        const uint16_t * p = (const uint16_t *)wn;
        for (int k = lane; k < K; k += kWaveSize) acc += fp16_to_fp32(p[k]) * xm[k];
    } else if (wtype == GGMLType::BF16) {
        const uint16_t * p = (const uint16_t *)wn;
        for (int k = lane; k < K; k += kWaveSize) acc += bf16_to_fp32(p[k]) * xm[k];
    } else if (wtype == GGMLType::Q4_0) {
        const block_q4_0 * b = (const block_q4_0 *)wn;
        const int nb = K / 32;
        for (int i = lane; i < nb; i += kWaveSize) acc += dot_q4_0(b[i], xm + i * 32);
    } else if (wtype == GGMLType::Q8_0) {
        const block_q8_0 * b = (const block_q8_0 *)wn;
        const int nb = K / 32;
        for (int i = lane; i < nb; i += kWaveSize) acc += dot_q8_0(b[i], xm + i * 32);
    } else if (wtype == GGMLType::Q4_K) {
        const block_q4_K * b = (const block_q4_K *)wn;
        const int nb = K / 256;
        for (int i = lane; i < nb; i += kWaveSize) acc += dot_q4_K(b[i], xm + i * 256);
    } else if (wtype == GGMLType::Q5_K) {
        const block_q5_K * b = (const block_q5_K *)wn;
        const int nb = K / 256;
        for (int i = lane; i < nb; i += kWaveSize) acc += dot_q5_K(b[i], xm + i * 256);
    } else if (wtype == GGMLType::Q6_K) {
        const block_q6_K * b = (const block_q6_K *)wn;
        const int nb = K / 256;
        for (int i = lane; i < nb; i += kWaveSize) acc += dot_q6_K(b[i], xm + i * 256);
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) Y[(size_t)m * N + n] = acc;
}

// Reference FlashAttention-style online-softmax causal attention over Q8_0 KV cache.
// One block (256 threads) handles one (query_token m, query_head hq).
// Supports BOTH standard 2-buffer (K, V) AND Gemma 4 1-buffer (V-only + on-the-fly k_norm & NEOX p-RoPE)!
__global__ void k_attention_q8_ref(
    const float * Q,
    const int8_t * K_qs,
    const uint16_t * K_d,
    const int8_t * V_qs,
    const uint16_t * V_d,
    const float * k_norm_w,
    const float * rope_freqs,
    const int32_t * positions,
    float * O,
    int32_t M,
    int32_t n_head_q,
    int32_t n_head_kv,
    int32_t head_dim,
    int32_t cache_capacity,
    int32_t swa_window,
    int32_t kv_max_pos,
    float freq_base,
    bool single_v_k_eq_v) {
    extern __shared__ float smem[];
    // smem layout:
    //   q_sh[head_dim]       (up to 512 floats)
    //   o_sh[head_dim]       (up to 512 floats)
    //   v_sh[head_dim]       (up to 512 floats, current token's dequantized V)
    //   red[32]              (32 floats for block reduction)
    float * q_sh = smem;
    float * o_sh = q_sh + head_dim;
    float * v_sh = o_sh + head_dim;
    float * red  = v_sh + head_dim;

    const int hq = blockIdx.x;
    const int m  = blockIdx.y;
    if (hq >= n_head_q || m >= M) return;

    const int gqa = n_head_q / n_head_kv;
    const int hkv = hq / gqa;
    const int32_t q_pos = positions[m];
    const int32_t k_start = (swa_window > 0 && q_pos >= swa_window) ? (q_pos - swa_window + 1) : 0;
    const int32_t k_end   = (kv_max_pos >= 0 && kv_max_pos < q_pos) ? kv_max_pos : q_pos;
    const int blocks_per_head = head_dim / 32;
    const int half_d = head_dim / 2;
    const float theta_scale = single_v_k_eq_v ? powf(freq_base, -2.0f / (float)head_dim) : 0.0f;

    const float * q_ptr = Q + ((size_t)m * n_head_q + hq) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        q_sh[d] = q_ptr[d];
        o_sh[d] = 0.0f;
    }
    __syncthreads();

    float row_max = -1e30f;
    float row_sum = 0.0f;

    for (int32_t kp = k_start; kp <= k_end; ++kp) {
        const int32_t slot_pos = (swa_window > 0) ? (kp % cache_capacity) : kp;
        const size_t tok_idx   = (size_t)hkv * cache_capacity + slot_pos;
        const int8_t * vq_p    = V_qs + tok_idx * head_dim;
        const uint16_t * vd_p  = V_d  + tok_idx * blocks_per_head;

        // Dequantize V[kp] into v_sh[0..head_dim-1]
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            v_sh[d] = fp16_to_fp32(vd_p[d >> 5]) * (float)vq_p[d];
        }
        __syncthreads();

        // Compute Q . K (Gemma 4 scale = 1.0f!)
        float partial = 0.0f;
        if (!single_v_k_eq_v) {
            const int8_t * kq_p   = K_qs + tok_idx * head_dim;
            const uint16_t * kd_p = K_d  + tok_idx * blocks_per_head;
            for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
                const float kval = fp16_to_fp32(kd_p[d >> 5]) * (float)kq_p[d];
                partial += q_sh[d] * kval;
            }
        } else {
            // Single-buffer K=V: K = NEOX_pRoPE(kp, V * k_norm_w)
            // Process pairs (j, j + half_d) for j in [0, half_d)
            for (int j = threadIdx.x; j < half_d; j += blockDim.x) {
                const float k0_pre = v_sh[j] * k_norm_w[j];
                const float k1_pre = v_sh[j + half_d] * k_norm_w[j + half_d];
                const float ff = rope_freqs ? rope_freqs[j] : 1.0f;
                float k0, k1;
                if (ff > 0.0f && ff < 1e20f) {
                    const float angle = ((float)kp * powf(theta_scale, (float)j)) / ff;
                    const float c = cosf(angle);
                    const float s = sinf(angle);
                    k0 = k0_pre * c - k1_pre * s;
                    k1 = k0_pre * s + k1_pre * c;
                } else {
                    k0 = k0_pre;
                    k1 = k1_pre;
                }
                partial += q_sh[j] * k0 + q_sh[j + half_d] * k1;
            }
        }

        const float score = block_reduce_sum(partial, red); // scale = 1.0f!

        // Online softmax update
        const float new_max = fmaxf(row_max, score);
        const float alpha   = expf(row_max - new_max);
        const float p_val   = expf(score - new_max);
        row_sum = row_sum * alpha + p_val;
        row_max = new_max;

        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            o_sh[d] = o_sh[d] * alpha + p_val * v_sh[d];
        }
        __syncthreads();
    }

    const float inv_sum = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;
    float * o_ptr = O + ((size_t)m * n_head_q + hq) * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        o_ptr[d] = o_sh[d] * inv_sum;
    }
}

__global__ void k_geglu(const float * gate, const float * up, float * out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = gelu_tanh_f32(gate[i]) * up[i];
}

__global__ void k_add_scale(const float * a, const float * b, const float * scale_dev, float * out, int64_t n) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const float s = scale_dev ? scale_dev[0] : 1.0f;
        out[i] = (a[i] + b[i]) * s;
    }
}

__global__ void k_concat_lastdim(const float * a, const float * b, float * out, int32_t M, int32_t D) {
    const int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t)M * (2 * D);
    if (idx >= total) return;
    const int32_t m = (int32_t)(idx / (2 * D));
    const int32_t c = (int32_t)(idx % (2 * D));
    out[idx] = (c < D) ? a[(size_t)m * D + c] : b[(size_t)m * D + (c - D)];
}

__global__ void k_softcap(float * x, int64_t n, float cap) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = cap * tanhf(x[i] / cap);
}

// Single-kernel 2-GPU host-pinned spin-sync AllReduce with wall_clock64() WDDM safety timeout.
__global__ void k_tp2_allreduce_f32(
    float * data,
    float * my_host_slot,
    const float * peer_host_slot,
    int * my_sig_base,
    const int * peer_sig_base,
    int * my_err_word,
    int token,
    uint64_t timeout_ticks,
    int64_t n_elems) {
    const int blk = blockIdx.x;
    const int nblk = gridDim.x;
    const int64_t chunk = (n_elems + nblk - 1) / nblk;
    const int64_t beg   = (int64_t)blk * chunk;
    const int64_t end   = (beg + chunk < n_elems) ? (beg + chunk) : n_elems;

    // Phase 1: publish this rank's slice to host-pinned buffer
    for (int64_t i = beg + threadIdx.x; i < end; i += blockDim.x) {
        my_host_slot[i] = data[i];
    }
    __syncthreads();

    // Phase 2: per-block arrival fence & peer spin-wait (with WDDM safety timeout)
    if (threadIdx.x == 0) {
        __threadfence_system();
        __hip_atomic_store(&my_sig_base[blk], token, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);

        uint64_t t0 = 0;
        uint32_t spin = 0;
        while (__hip_atomic_load(&peer_sig_base[blk], __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM) != token) {
            __builtin_amdgcn_s_sleep(4);
            if (timeout_ticks != 0 && ((++spin) & 1023u) == 0u) {
                const uint64_t now = wall_clock64();
                if (t0 == 0) {
                    t0 = now;
                } else if (now - t0 > timeout_ticks) {
                    __hip_atomic_store(my_err_word, token, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                    __threadfence_system();
                    break;
                }
            }
        }
    }
    __syncthreads();

    // Phase 3: read peer slice and sum identically on both GPUs
    for (int64_t i = beg + threadIdx.x; i < end; i += blockDim.x) {
        data[i] = data[i] + peer_host_slot[i];
    }
}

} // namespace

void launch_embed_lookup(
    hipStream_t stream, GGMLType wtype, const void * weight,
    int32_t vocab_start, int32_t vocab_count, int32_t n_embd,
    const int32_t * tokens_dev, int32_t n_tokens, float scale, float * out) {
    if (n_tokens <= 0) return;
    if (!native_blocks(wtype) && wtype != GGMLType::Q5_K && reads_blocks(wtype, n_embd))
        return launch_block_embed(stream, wtype, weight, vocab_start, vocab_count, n_embd, tokens_dev, n_tokens, scale, out);
    k_embed_lookup<<<dim3(n_tokens), dim3(256), 0, stream>>>(
        wtype, (const uint8_t *)weight, vocab_start, vocab_count, n_embd, tokens_dev, n_tokens, scale, out);
}

void launch_rms_norm(
    hipStream_t stream, const float * x, const float * w, float * out,
    int32_t n_rows, int32_t dim, float eps) {
    if (n_rows <= 0) return;
    const int threads = (dim <= 256) ? 128 : 256;
    k_rms_norm<<<dim3(n_rows), dim3(threads), 0, stream>>>(x, w, out, n_rows, dim, eps);
}

void launch_rope_neox(
    hipStream_t stream, const float * src, float * dst,
    const int32_t * positions_dev, const float * rope_freqs,
    int32_t n_tokens, int32_t n_heads, int32_t head_dim, float freq_base) {
    if (n_tokens <= 0 || n_heads <= 0) return;
    const int half_d = head_dim / 2;
    k_rope_neox<<<dim3(n_heads, n_tokens), dim3(half_d), 0, stream>>>(
        src, dst, positions_dev, rope_freqs, n_tokens, n_heads, head_dim, freq_base);
}

void launch_store_kv_q8_0(
    hipStream_t stream, const float * src, int8_t * kv_qs, uint16_t * kv_d,
    const int32_t * positions_dev, int32_t n_tokens, int32_t n_kv_heads,
    int32_t head_dim, int32_t cache_capacity, bool is_swa_ring) {
    const int total = n_tokens * n_kv_heads * (head_dim / 32);
    if (total <= 0) return;
    const int threads = 256;
    const int blocks  = (total + threads - 1) / threads;
    k_store_kv_q8_0<<<dim3(blocks), dim3(threads), 0, stream>>>(
        src, kv_qs, kv_d, positions_dev, n_tokens, n_kv_heads, head_dim, cache_capacity, is_swa_ring);
}

void launch_matmul_quant_ref(
    hipStream_t stream, GGMLType wtype, const void * W,
    const float * X, float * Y, int32_t M, int32_t N, int32_t K) {
    if (M <= 0 || N <= 0) return;
    constexpr int kWarpsPerBlock = 8; // 256 threads
    const int grid_x = (N + kWarpsPerBlock - 1) / kWarpsPerBlock;
    k_matmul_quant_ref<<<dim3(grid_x, M), dim3(kWarpsPerBlock * kWaveSize), 0, stream>>>(
        wtype, (const uint8_t *)W, X, Y, M, N, K);
}

void launch_attention_q8_ref(
    hipStream_t stream, const float * Q,
    const int8_t * K_qs, const uint16_t * K_d,
    const int8_t * V_qs, const uint16_t * V_d,
    const float * k_norm_w, const float * rope_freqs,
    const int32_t * positions_dev, float * O,
    int32_t M, int32_t n_head_q, int32_t n_head_kv, int32_t head_dim,
    int32_t cache_capacity, int32_t swa_window, int32_t kv_max_pos, float freq_base, bool single_v_k_eq_v) {
    if (M <= 0 || n_head_q <= 0) return;
    const size_t smem_bytes = (size_t)(3 * head_dim + 32) * sizeof(float);
    k_attention_q8_ref<<<dim3(n_head_q, M), dim3(256), smem_bytes, stream>>>(
        Q, K_qs, K_d, V_qs, V_d, k_norm_w, rope_freqs, positions_dev, O,
        M, n_head_q, n_head_kv, head_dim, cache_capacity, swa_window, kv_max_pos, freq_base, single_v_k_eq_v);
}

void launch_geglu(hipStream_t stream, const float * gate, const float * up, float * out, int64_t n) {
    if (n <= 0) return;
    const int threads = 256;
    k_geglu<<<dim3((unsigned)((n + threads - 1) / threads)), dim3(threads), 0, stream>>>(gate, up, out, n);
}

void launch_add_scale(hipStream_t stream, const float * a, const float * b, const float * scale_dev, float * out, int64_t n) {
    if (n <= 0) return;
    const int threads = 256;
    k_add_scale<<<dim3((unsigned)((n + threads - 1) / threads)), dim3(threads), 0, stream>>>(a, b, scale_dev, out, n);
}

void launch_concat_lastdim(hipStream_t stream, const float * a, const float * b, float * out, int32_t M, int32_t D) {
    const int64_t total = (int64_t)M * (2 * D);
    if (total <= 0) return;
    const int threads = 256;
    k_concat_lastdim<<<dim3((unsigned)((total + threads - 1) / threads)), dim3(threads), 0, stream>>>(a, b, out, M, D);
}

void launch_softcap(hipStream_t stream, float * x, int64_t n, float cap) {
    if (n <= 0 || cap <= 0.0f) return;
    const int threads = 256;
    k_softcap<<<dim3((unsigned)((n + threads - 1) / threads)), dim3(threads), 0, stream>>>(x, n, cap);
}

void launch_tp2_allreduce_f32(
    hipStream_t stream, TP2AllReduceRing & ring, int rank, int slot, int token,
    float * data, int64_t n_elems) {
    if (n_elems <= 0) return;
    const int peer = 1 - rank;
    const int nblk = (n_elems <= 16384) ? 4 : TP2AllReduceRing::kMaxBlocks;
    float * my_slot   = ring.dev_buf[rank] + (size_t)slot * ring.slot_elems;
    const float * peer_slot = ring.dev_buf[peer] + (size_t)slot * ring.slot_elems;
    int * my_sig      = ring.dev_sig + ((size_t)slot * 2 + rank) * TP2AllReduceRing::kMaxBlocks;
    const int * peer_sig = ring.dev_sig + ((size_t)slot * 2 + peer) * TP2AllReduceRing::kMaxBlocks;
    k_tp2_allreduce_f32<<<dim3(nblk), dim3(256), 0, stream>>>(
        data, my_slot, peer_slot, my_sig, peer_sig, &ring.dev_err[rank],
        token, ring.timeout_ticks[rank], n_elems);
}

} // namespace g4
