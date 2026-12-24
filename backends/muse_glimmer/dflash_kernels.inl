// DFlash-2 drafter kernels for Muse-Glimmer (included by kernels.hip inside namespace mg; see dflash.hpp for the math).
// None of these run on the target's path, so they are free to differ numerically from the decode kernels.
// The file is compiled with -ffast-math (finite-math-only), so "empty" uses a finite sentinel, never +-inf / NaN tests.
constexpr float kDflNegBig = -3.0e38f;

// One warp quantizes its 32 values (one per lane) into a Q8_1 block (the Muse decode kernels' exact rule).
__device__ __forceinline__ void dfl_store_q8(float y, block_q8_1 & dst, int lane) {
    const float amax = warp_max32(fabsf(y));
    const float d = amax / 127.0f;
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(y * inv_d);
    q = max(-127, min(127, q));
    const int32_t sum_q = warp_sum32_i32(q);
    dst.qs[lane] = static_cast<int8_t>(q);
    if (lane == 0) {
        dst.d = d;
        dst.s = d * static_cast<float>(sum_q);
        dst.pad[0] = 0;
        dst.pad[1] = 0;
    }
}

__global__ __launch_bounds__(256) void k_dfl_copy_rows(const float * __restrict__ src, size_t src_stride, float * __restrict__ dst,
                                                       size_t dst_stride, int32_t n) {
    const int m = blockIdx.y;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < n; i += gridDim.x * 256)
        dst[static_cast<size_t>(m) * dst_stride + i] = src[static_cast<size_t>(m) * src_stride + i];
}

void launch_dfl_copy_rows(hipStream_t stream, const float * src, size_t src_stride, float * dst, size_t dst_stride,
                          int32_t M, int32_t n) {
    if (M <= 0 || n <= 0) return;
    const int gx = std::min((n + 255) / 256, 32);
    k_dfl_copy_rows<<<dim3(gx, M), dim3(256), 0, stream>>>(src, src_stride, dst, dst_stride, n);
}

// Grid (M), block 256: element tid of every 256-wide Q4_K superblock (same decode as k_embd_rms_norm_q4k).
__global__ __launch_bounds__(256) void k_dfl_dequant_q4k_rows(const block_q4_K * __restrict__ rows, float * __restrict__ out, int32_t dim) {
    const int m = blockIdx.x, tid = threadIdx.x;
    const int nb = dim >> 8;
    const block_q4_K * row = rows + static_cast<size_t>(m) * nb;
    const int chunk = tid >> 6, is_hi = (tid >> 5) & 1, j = tid & 31;
    for (int ib = 0; ib < nb; ++ib) {
        const block_q4_K & b = row[ib];
        const float d = fp16_to_fp32(b.d), dmin = fp16_to_fp32(b.dmin);
        uint8_t sc, mn;
        get_scale_min_k4(chunk * 2 + is_hi, b.scales, sc, mn);
        const uint8_t byte = b.qs[chunk * 32 + j];
        const int q = is_hi ? (byte >> 4) : (byte & 0x0F);
        out[static_cast<size_t>(m) * dim + ib * 256 + tid] = d * static_cast<float>(sc) * static_cast<float>(q) - dmin * static_cast<float>(mn);
    }
}

void launch_dfl_dequant_q4k_rows(hipStream_t stream, const void * rows_q4k, float * out, int32_t M, int32_t dim) {
    if (M <= 0 || dim <= 0 || (dim & 255)) return;
    k_dfl_dequant_q4k_rows<<<dim3(M), dim3(256), 0, stream>>>(static_cast<const block_q4_K *>(rows_q4k), out, dim);
}

// Grid (M), block 256 (8 warps): one row per block; Q8_1 / FP16 / FP32 outputs of the normalized row.
__global__ __launch_bounds__(256) void k_dfl_rms_norm(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ out_f32,
                                                      block_q8_1 * __restrict__ out_q8, uint16_t * __restrict__ out_f16, int32_t n, float eps) {
    __shared__ float red[8];
    const int m = blockIdx.x, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const float * xr = x + static_cast<size_t>(m) * n;
    float ss = 0.0f;
    for (int i = tid; i < n; i += 256) { const float v = xr[i]; ss += v * v; }
    ss = warp_sum32(ss);
    if (lane == 0) red[wid] = ss;
    __syncthreads();
    float tot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) tot += red[i];
    const float inv = rsqrtf(tot / static_cast<float>(n) + eps);
    const int nb = n >> 5;
    for (int b = wid; b < nb; b += 8) {
        const int i = b * 32 + lane;
        const float y = xr[i] * inv * (w ? w[i] : 1.0f);
        if (out_f32) out_f32[static_cast<size_t>(m) * n + i] = y;
        if (out_f16) out_f16[static_cast<size_t>(m) * n + i] = fp32_to_fp16(y);
        if (out_q8) dfl_store_q8(y, out_q8[static_cast<size_t>(m) * nb + b], lane);
    }
}

void launch_dfl_rms_norm(hipStream_t stream, const float * x, const float * w, float * out_f32, block_q8_1 * out_q8,
                         uint16_t * out_f16, int32_t M, int32_t n, float eps) {
    if (M <= 0 || n <= 0 || (n & 31)) return;
    k_dfl_rms_norm<<<dim3(M), dim3(256), 0, stream>>>(x, w, out_f32, out_q8, out_f16, n, eps);
}

// Grid (ceil(K / 32 / 8), M), block 256: a warp per 32-value block.
__global__ __launch_bounds__(256) void k_dfl_quant_q8_1(const float * __restrict__ x, block_q8_1 * __restrict__ out, int32_t K) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), m = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= K) return;
    dfl_store_q8(x[static_cast<size_t>(m) * K + blk * 32 + lane], out[static_cast<size_t>(m) * (K >> 5) + blk], lane);
}

void launch_dfl_quant_q8_1(hipStream_t stream, const float * x, block_q8_1 * out, int32_t M, int32_t K) {
    if (M <= 0 || K <= 0 || (K & 31)) return;
    k_dfl_quant_q8_1<<<dim3(((K >> 5) + 7) / 8, M), dim3(256), 0, stream>>>(x, out, K);
}

__global__ __launch_bounds__(256) void k_dfl_to_f16(const float * __restrict__ x, uint16_t * __restrict__ out, int64_t n) {
    for (int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x; i < n; i += static_cast<int64_t>(gridDim.x) * 256)
        out[i] = fp32_to_fp16(x[i]);
}

void launch_dfl_to_f16(hipStream_t stream, const float * x, uint16_t * out, int64_t n) {
    if (n <= 0) return;
    const int64_t blocks = std::min<int64_t>((n + 255) / 256, 4096);
    k_dfl_to_f16<<<dim3(static_cast<unsigned>(blocks)), dim3(256), 0, stream>>>(x, out, n);
}

// ---- multi-row Q4_K x Q8_1 GEMV: the g4 decode GEMV's lane layout (4 lanes per Q4_K block, 8 blocks per wave
// step), with the M <= MR activation rows sharing every weight load and RPW output rows per wave sharing every
// activation load. At M = 8 the activation side dominates the on-chip traffic (per wave step 16 KB of Q8_1 rows
// against 1 KB of weights per output row), so RPW = 2 / 4 cuts the L0 load count per weight byte 2x / 4x.
// Per output row the accumulation order is the same for every RPW (bitwise identical results).
// EXACT: M == MR (M = 1..8 get their own instantiation, so no row loop carries a runtime bound); otherwise rows
// >= M are predicated off (MR = 16 for 9..16 rows).
template <int MR, int RPW, bool EXACT, bool VERIFY>
__global__ __launch_bounds__(256) void k_dfl_gemv_q4k(const block_q4_K * __restrict__ W, const block_q8_1 * __restrict__ X,
                                                      float * __restrict__ Y, int32_t M, int32_t N, int32_t K) {
    const int rows = EXACT ? MR : M;
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n0 = (blockIdx.x * 8 + wid) * RPW;
    if (n0 >= N) return;
    const int nb_k = K >> 8, nb_x = K >> 5;
    const block_q4_K * row_w[RPW];
    #pragma unroll
    for (int j = 0; j < RPW; ++j) row_w[j] = W + static_cast<size_t>(min(n0 + j, N - 1)) * nb_k;   // tail rows: reload the last
    float acc[RPW][MR];
    #pragma unroll
    for (int j = 0; j < RPW; ++j) {
        #pragma unroll
        for (int m = 0; m < MR; ++m) acc[j][m] = 0.0f;
    }
    const int blk_in_wave = lane >> 2, chunk = lane & 3;
    for (int ib = blk_in_wave; ib < nb_k; ib += 8) {
        float d1[RPW], dm1[RPW], d2[RPW], dm2[RPW];
        uint32_t w8[RPW][8];
        #pragma unroll
        for (int j = 0; j < RPW; ++j) {
            const block_q4_K & b = row_w[j][ib];
            const uint4 v0 = load_u128_unaligned(b.qs + chunk * 32 + 0);
            const uint4 v1 = load_u128_unaligned(b.qs + chunk * 32 + 16);
            w8[j][0] = v0.x; w8[j][1] = v0.y; w8[j][2] = v0.z; w8[j][3] = v0.w;
            w8[j][4] = v1.x; w8[j][5] = v1.y; w8[j][6] = v1.z; w8[j][7] = v1.w;
            const float d = fp16_to_fp32(b.d), dmin = fp16_to_fp32(b.dmin);
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(chunk * 2 + 0, b.scales, sc0, m0);
            get_scale_min_k4(chunk * 2 + 1, b.scales, sc1, m1);
            d1[j] = d * static_cast<float>(sc0); dm1[j] = dmin * static_cast<float>(m0);
            d2[j] = d * static_cast<float>(sc1); dm2[j] = dmin * static_cast<float>(m1);
        }
        const int xb0 = ib * 8 + chunk * 2, xb1 = xb0 + 1;
        #pragma unroll
        for (int m = 0; m < MR; ++m) {
            if (!EXACT && m >= rows) continue;   // uniform predicate; the loop stays fully unrolled
            const block_q8_1 & x0 = X[static_cast<size_t>(m) * nb_x + xb0];
            const block_q8_1 & x1 = X[static_cast<size_t>(m) * nb_x + xb1];
            const uint4 a0 = load_u128_unaligned(x0.qs + 0), b0 = load_u128_unaligned(x0.qs + 16);
            const uint4 a1 = load_u128_unaligned(x1.qs + 0), b1 = load_u128_unaligned(x1.qs + 16);
            const int32_t x0a[8] = {static_cast<int32_t>(a0.x), static_cast<int32_t>(a0.y), static_cast<int32_t>(a0.z), static_cast<int32_t>(a0.w),
                                    static_cast<int32_t>(b0.x), static_cast<int32_t>(b0.y), static_cast<int32_t>(b0.z), static_cast<int32_t>(b0.w)};
            const int32_t x1a[8] = {static_cast<int32_t>(a1.x), static_cast<int32_t>(a1.y), static_cast<int32_t>(a1.z), static_cast<int32_t>(a1.w),
                                    static_cast<int32_t>(b1.x), static_cast<int32_t>(b1.y), static_cast<int32_t>(b1.z), static_cast<int32_t>(b1.w)};
            const float x0d = x0.d, x0s = x0.s, x1d = x1.d, x1s = x1.s;
            #pragma unroll
            for (int j = 0; j < RPW; ++j) {
                int dot0 = 0, dot1 = 0;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    dot0 = sdot4_i32(static_cast<int32_t>(w8[j][k] & 0x0F0F0F0Fu), x0a[k], dot0);
                    dot1 = sdot4_i32(static_cast<int32_t>((w8[j][k] >> 4) & 0x0F0F0F0Fu), x1a[k], dot1);
                }
                if constexpr (VERIFY) {
                    // Match g4::q4_k_accumulate, including its explicit rounding points.
                    #pragma clang fp reassociate(off) contract(off)
                    const float right = __builtin_fmaf(d2[j] * x1d, float(dot1), -dm2[j] * x1s);
                    acc[j][m] += __builtin_fmaf(d1[j] * x0d, float(dot0), right - dm1[j] * x0s);
                } else acc[j][m] += (d1[j] * x0d * static_cast<float>(dot0) - dm1[j] * x0s) + (d2[j] * x1d * static_cast<float>(dot1) - dm2[j] * x1s);
            }
        }
    }
    #pragma unroll
    for (int j = 0; j < RPW; ++j) {
        #pragma unroll
        for (int m = 0; m < MR; ++m) {
            if (!EXACT && m >= rows) continue;
            float a = acc[j][m];
            if constexpr (VERIFY) {
                // g4::warp_reduce_sum uses increasing XOR distances.
                #pragma unroll
                for (int delta = 1; delta <= 16; delta *= 2) a += __shfl_xor(a, delta, 32);
            } else a = warp_sum32(a);
            if (lane == 0 && n0 + j < N) Y[static_cast<size_t>(m) * N + n0 + j] = a;
        }
    }
}

// Rows per wave: enough blocks for every CU (>= 2 x 64 blocks of 8 waves) decides how far RPW can go, the
// accumulator count caps it. gfx1201 VGPRs (occupancy) at M = 8: RPW 1 / 2 / 4 = 107 (12) / 120 (12) / 185 (8),
// no scratch; M = 16: RPW 1 / 2 = 65 / 114, RPW 4 spills (not built). (The old M <= 8 kernel with a runtime row
// bound held 202 VGPRs / occupancy 7 at RPW 1.)
// MOFU_MUSE_DFLASH_GEMV_RPW=1|2|4 forces a value (A/B, still capped); results are identical for every value.
static int dfl_gemv_rpw(int32_t M, int32_t N) {
    static const int forced = [] {
        const char * e = std::getenv("MOFU_MUSE_DFLASH_GEMV_RPW");
        const int x = (e && *e) ? std::atoi(e) : 0;
        return (x == 1 || x == 2 || x == 4) ? x : 0;
    }();
    int r = forced;
    if (!r) r = (N >= 8 * 4 * 128) ? 4 : (N >= 8 * 2 * 128) ? 2 : 1;
    if (M > 8 && r > 2) r = 2;
    return r;
}

template <int MR, bool EXACT, bool VERIFY = false>
static void launch_dfl_gemv_q4k_mr(hipStream_t stream, int rpw, const block_q4_K * w, const block_q8_1 * X, float * Y,
                                   int32_t M, int32_t N, int32_t K) {
    const dim3 block(256);
    if constexpr (MR <= 8) {
        if (rpw == 4) { k_dfl_gemv_q4k<MR, 4, EXACT, VERIFY><<<dim3((N + 31) / 32), block, 0, stream>>>(w, X, Y, M, N, K); return; }
    }
    if (rpw >= 2) { k_dfl_gemv_q4k<MR, 2, EXACT, VERIFY><<<dim3((N + 15) / 16), block, 0, stream>>>(w, X, Y, M, N, K); return; }
    k_dfl_gemv_q4k<MR, 1, EXACT, VERIFY><<<dim3((N + 7) / 8), block, 0, stream>>>(w, X, Y, M, N, K);
}

bool launch_verify_gemv_q4k(hipStream_t stream, const void * W, const block_q8_1 * X, float * Y, int32_t M, int32_t N, int32_t K) {
    if (M < 5 || M > 8 || N <= 0 || K <= 0 || (K & 255)) return false;
    const auto * w = static_cast<const block_q4_K *>(W);
    const int rpw = dfl_gemv_rpw(M, N);
    switch (M) {
        case 5: launch_dfl_gemv_q4k_mr<5, true, true>(stream, rpw, w, X, Y, M, N, K); break;
        case 6: launch_dfl_gemv_q4k_mr<6, true, true>(stream, rpw, w, X, Y, M, N, K); break;
        case 7: launch_dfl_gemv_q4k_mr<7, true, true>(stream, rpw, w, X, Y, M, N, K); break;
        case 8: launch_dfl_gemv_q4k_mr<8, true, true>(stream, rpw, w, X, Y, M, N, K); break;
    }
    return true;
}

bool launch_dfl_gemv_q4k(hipStream_t stream, const void * W, const block_q8_1 * X, float * Y, int32_t M, int32_t N, int32_t K) {
    if (M <= 0 || M > 16 || N <= 0 || K <= 0 || (K & 255)) return false;
    const auto * w = static_cast<const block_q4_K *>(W);
    const int rpw = dfl_gemv_rpw(M, N);
    switch (M) {
        case 1: launch_dfl_gemv_q4k_mr<1, true>(stream, rpw, w, X, Y, M, N, K); break;
        case 2: launch_dfl_gemv_q4k_mr<2, true>(stream, rpw, w, X, Y, M, N, K); break;
        case 3: launch_dfl_gemv_q4k_mr<3, true>(stream, rpw, w, X, Y, M, N, K); break;
        case 4: launch_dfl_gemv_q4k_mr<4, true>(stream, rpw, w, X, Y, M, N, K); break;
        case 5: launch_dfl_gemv_q4k_mr<5, true>(stream, rpw, w, X, Y, M, N, K); break;
        case 6: launch_dfl_gemv_q4k_mr<6, true>(stream, rpw, w, X, Y, M, N, K); break;
        case 7: launch_dfl_gemv_q4k_mr<7, true>(stream, rpw, w, X, Y, M, N, K); break;
        case 8: launch_dfl_gemv_q4k_mr<8, true>(stream, rpw, w, X, Y, M, N, K); break;
        default: launch_dfl_gemv_q4k_mr<16, false>(stream, rpw, w, X, Y, M, N, K); break;
    }
    return true;
}

// ---- multi-row BF16 GEMV: one wave per output row, 8 bf16 per lane per step of 256.
template <int MR>
__global__ __launch_bounds__(256) void k_dfl_gemv_bf16(const uint16_t * __restrict__ W, const float * __restrict__ X, float * __restrict__ Y,
                                                       int32_t M, int32_t N, int32_t K) {
    const int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int n = blockIdx.x * 8 + wid;
    if (n >= N) return;
    const uint16_t * row = W + static_cast<size_t>(n) * K;
    float acc[MR];
    #pragma unroll
    for (int m = 0; m < MR; ++m) acc[m] = 0.0f;
    for (int k0 = lane * 8; k0 < K; k0 += 256) {
        const uint4 wv = load_u128_unaligned(row + k0);
        const uint32_t u[4] = {wv.x, wv.y, wv.z, wv.w};
        float wf[8];
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            wf[2 * e + 0] = __uint_as_float(u[e] << 16);
            wf[2 * e + 1] = __uint_as_float(u[e] & 0xffff0000u);
        }
        #pragma unroll
        for (int m = 0; m < MR; ++m) {
            if (m >= M) break;
            const float * xr = X + static_cast<size_t>(m) * K + k0;
            const float4 a = *reinterpret_cast<const float4 *>(xr);
            const float4 b = *reinterpret_cast<const float4 *>(xr + 4);
            float s = acc[m];
            s = fmaf(wf[0], a.x, s); s = fmaf(wf[1], a.y, s); s = fmaf(wf[2], a.z, s); s = fmaf(wf[3], a.w, s);
            s = fmaf(wf[4], b.x, s); s = fmaf(wf[5], b.y, s); s = fmaf(wf[6], b.z, s); s = fmaf(wf[7], b.w, s);
            acc[m] = s;
        }
    }
    #pragma unroll
    for (int m = 0; m < MR; ++m) {
        if (m >= M) break;
        const float a = warp_sum32(acc[m]);
        if (lane == 0) Y[static_cast<size_t>(m) * N + n] = a;
    }
}

bool launch_dfl_gemv_bf16(hipStream_t stream, const uint16_t * W, const float * X, float * Y, int32_t M, int32_t N, int32_t K) {
    if (M <= 0 || M > 16 || N <= 0 || K <= 0 || (K & 255)) return false;
    const dim3 grid((N + 7) / 8), block(256);
    if (M <= 4) k_dfl_gemv_bf16<4><<<grid, block, 0, stream>>>(W, X, Y, M, N, K);
    else if (M <= 8) k_dfl_gemv_bf16<8><<<grid, block, 0, stream>>>(W, X, Y, M, N, K);
    else k_dfl_gemv_bf16<16><<<grid, block, 0, stream>>>(W, X, Y, M, N, K);
    return true;
}

// Grid (ceil(H / 32 / 8), rows), block 256: a warp per 32 channels of one row.
__global__ __launch_bounds__(256) void k_dfl_conv(const float * __restrict__ x, const float * __restrict__ dyn, int32_t dyn_stride,
                                                  const float * __restrict__ base, int32_t side, const float * resid, float * out_f32,
                                                  block_q8_1 * __restrict__ out_q8, int32_t H, int32_t group) {
    const int blk = blockIdx.x * 8 + (threadIdx.x >> 5), b = blockIdx.y, lane = threadIdx.x & 31;
    if (blk * 32 >= H) return;
    const int c = blk * 32 + lane;
    const int groups = H / group;
    float acc = 0.0f;
    #pragma unroll
    for (int tap = 0; tap < 2; ++tap) {
        if (b - tap < 0) continue;
        const float w = base[static_cast<size_t>(side) * 2 * H + static_cast<size_t>(tap) * H + c] +
                        dyn[static_cast<size_t>(b) * dyn_stride + side * 2 * groups + tap * groups + c / group];
        acc = fmaf(w, x[static_cast<size_t>(b - tap) * H + c], acc);
    }
    const float v = resid ? resid[static_cast<size_t>(b) * H + c] + acc : acc;
    if (out_f32) out_f32[static_cast<size_t>(b) * H + c] = v;
    if (out_q8) dfl_store_q8(v, out_q8[static_cast<size_t>(b) * (H >> 5) + blk], lane);
}

void launch_dfl_conv(hipStream_t stream, const float * x, const float * dyn, int32_t dyn_stride, const float * base, int32_t side,
                     const float * resid, float * out_f32, block_q8_1 * out_q8, int32_t rows, int32_t H, int32_t group) {
    if (rows <= 0 || H <= 0 || (H & 31) || group <= 0 || (H % group)) return;
    k_dfl_conv<<<dim3(((H >> 5) + 7) / 8, rows), dim3(256), 0, stream>>>(x, dyn, dyn_stride, base, side, resid, out_f32, out_q8, H, group);
}

// RMSNorm over one 128-dim head (thread d of 128) then NEOX RoPE at `pos`; y / red are block scratch.
__device__ __forceinline__ float dfl_head_norm_rope(float x, const float * __restrict__ w, float eps, int32_t pos, float base,
                                                    float * y, float * red) {
    const int d = threadIdx.x;
    float ss = warp_sum32(x * x);
    if ((d & 31) == 0) red[d >> 5] = ss;
    __syncthreads();
    const float v = x * rsqrtf((red[0] + red[1] + red[2] + red[3]) / 128.0f + eps) * w[d];
    y[d] = v;
    __syncthreads();
    const int i = d & 63;
    const double inv = pow(static_cast<double>(base), -static_cast<double>(2 * i) / 128.0);
    double ang = static_cast<double>(pos) * inv;
    const double two_pi = 6.283185307179586476925286766559;
    ang -= two_pi * rint(ang / two_pi);
    float sn, cs;
    sincosf(static_cast<float>(ang), &sn, &cs);
    return d < 64 ? v * cs - y[d + 64] * sn : v * cs + y[d - 64] * sn;
}

__global__ __launch_bounds__(128) void k_dfl_head_norm_rope(const float * __restrict__ in, const float * __restrict__ w, float * __restrict__ out,
                                                            int32_t heads, int32_t pos0, const int32_t * __restrict__ args,
                                                            float base, float eps) {
    __shared__ float y[128];
    __shared__ float red[4];
    const int m = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int32_t p0 = args ? args[0] : pos0;   // graph mode: DflStepArgs::s
    const size_t at = (static_cast<size_t>(m) * heads + h) * 128 + d;
    out[at] = dfl_head_norm_rope(in[at], w, eps, p0 + m, base, y, red);
}

void launch_dfl_head_norm_rope(hipStream_t stream, const float * in, const float * w, float * out, int32_t M, int32_t heads,
                               int32_t pos0, float base, float eps, const int32_t * args_dev) {
    if (M <= 0 || heads <= 0) return;
    k_dfl_head_norm_rope<<<dim3(M, heads), dim3(128), 0, stream>>>(in, w, out, heads, pos0, args_dev, base, eps);
}

__global__ __launch_bounds__(128) void k_dfl_ctx_kv_ring(const float * __restrict__ k_in, const float * __restrict__ v_in, const float * __restrict__ k_norm,
                                                         uint16_t * __restrict__ ring_k, uint16_t * __restrict__ ring_v, int32_t heads,
                                                         int32_t slots, int32_t pos0, float base, float eps) {
    __shared__ float y[128];
    __shared__ float red[4];
    const int m = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    const int32_t pos = pos0 + m;
    const size_t in_at = (static_cast<size_t>(m) * heads + h) * 128 + d;
    const float kv = dfl_head_norm_rope(k_in[in_at], k_norm, eps, pos, base, y, red);
    const size_t at = (static_cast<size_t>(h) * slots + static_cast<size_t>(pos % slots)) * 128 + d;
    ring_k[at] = fp32_to_fp16(kv);
    ring_v[at] = fp32_to_fp16(v_in[in_at]);
}

void launch_dfl_ctx_kv_ring(hipStream_t stream, const float * k_in, const float * v_in, const float * k_norm,
                            uint16_t * ring_k, uint16_t * ring_v, int32_t M, int32_t heads, int32_t slots, int32_t pos0,
                            float base, float eps) {
    if (M <= 0 || heads <= 0 || slots <= 0 || M > slots) return;
    k_dfl_ctx_kv_ring<<<dim3(M, heads), dim3(128), 0, stream>>>(k_in, v_in, k_norm, ring_k, ring_v, heads, slots, pos0, base, eps);
}

__device__ __forceinline__ float4 dfl_load_h4(const uint16_t * p) {
    const uint2 u = *reinterpret_cast<const uint2 *>(p);
    return make_float4(fp16_to_fp32(static_cast<uint16_t>(u.x & 0xffffu)), fp16_to_fp32(static_cast<uint16_t>(u.x >> 16)),
                       fp16_to_fp32(static_cast<uint16_t>(u.y & 0xffffu)), fp16_to_fp32(static_cast<uint16_t>(u.y >> 16)));
}

// Grid (n_q, B), block 256: 8 waves split the keys of one (head, row) query, online softmax per wave, LDS merge;
// waves 0..3 then quantize the 128 outputs as the 4 Q8_1 blocks of the head.
__global__ __launch_bounds__(256) void k_dfl_attention(const float * __restrict__ q, const uint16_t * __restrict__ ring_k,
                                                       const uint16_t * __restrict__ ring_v, const float * __restrict__ kb,
                                                       const float * __restrict__ vb, block_q8_1 * __restrict__ out_q8, int32_t B,
                                                       int32_t n_q, int32_t n_kv, int32_t slots, int32_t window, int32_t s_imm,
                                                       int32_t lo_imm, int32_t hi_imm, const int32_t * __restrict__ args) {
    __shared__ float sm[8], sl[8];
    // graph mode: (s, lo, hi) = DflStepArgs on the device, written by the round's single H2D
    const int32_t s = args ? args[0] : s_imm, lo = args ? args[1] : lo_imm, hi = args ? args[2] : hi_imm;
    __shared__ float so[8][128];
    const int h = blockIdx.x, b = blockIdx.y, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int kvh = h / (n_q / n_kv);
    const float scale = rsqrtf(128.0f);
    float4 qv = *reinterpret_cast<const float4 *>(q + (static_cast<size_t>(b) * n_q + h) * 128 + lane * 4);
    qv.x *= scale; qv.y *= scale; qv.z *= scale; qv.w *= scale;
    const int lo_b = max(lo, s + b - window + 1);
    const int nctx = max(0, hi - lo_b);
    const int ntot = nctx + B;
    float mx = kDflNegBig, l = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int t = wid; t < ntot; t += 8) {
        float4 kk, vv;
        if (t < nctx) {
            const int slot = (lo_b + t) % slots;
            const size_t at = (static_cast<size_t>(kvh) * slots + slot) * 128 + lane * 4;
            kk = dfl_load_h4(ring_k + at);
            vv = dfl_load_h4(ring_v + at);
        } else {
            const size_t at = (static_cast<size_t>(t - nctx) * n_kv + kvh) * 128 + lane * 4;
            kk = *reinterpret_cast<const float4 *>(kb + at);
            vv = *reinterpret_cast<const float4 *>(vb + at);
        }
        const float sc = warp_sum32(qv.x * kk.x + qv.y * kk.y + qv.z * kk.z + qv.w * kk.w);
        const float mn = fmaxf(mx, sc);
        const float corr = __expf(mx - mn);   // first key: exp(-3e38 - sc) = 0
        const float p = __expf(sc - mn);
        l = l * corr + p;
        a0 = a0 * corr + p * vv.x; a1 = a1 * corr + p * vv.y; a2 = a2 * corr + p * vv.z; a3 = a3 * corr + p * vv.w;
        mx = mn;
    }
    if (lane == 0) { sm[wid] = mx; sl[wid] = l; }
    so[wid][lane * 4 + 0] = a0; so[wid][lane * 4 + 1] = a1; so[wid][lane * 4 + 2] = a2; so[wid][lane * 4 + 3] = a3;
    __syncthreads();
    if (tid >= 128) return;
    float M = kDflNegBig;
    #pragma unroll
    for (int w = 0; w < 8; ++w)
        if (sl[w] > 0.0f) M = fmaxf(M, sm[w]);
    float L = 0.0f, o = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (!(sl[w] > 0.0f)) continue;   // a wave without keys
        const float e = __expf(sm[w] - M);
        L += sl[w] * e;
        o += so[w][tid] * e;
    }
    const float y = L > 0.0f ? o / L : 0.0f;
    dfl_store_q8(y, out_q8[static_cast<size_t>(b) * (n_q * 4) + h * 4 + wid], lane);
}

void launch_dfl_attention(hipStream_t stream, const float * q, const uint16_t * ring_k, const uint16_t * ring_v,
                          const float * kb, const float * vb, block_q8_1 * out_q8, int32_t B, int32_t n_q, int32_t n_kv,
                          int32_t slots, int32_t window, int32_t s, int32_t lo, int32_t hi, const int32_t * args_dev) {
    if (B <= 0 || n_q <= 0 || n_kv <= 0 || (n_q % n_kv) || slots <= 0) return;
    k_dfl_attention<<<dim3(n_q, B), dim3(256), 0, stream>>>(q, ring_k, ring_v, kb, vb, out_q8, B, n_q, n_kv, slots, window, s, lo, hi,
                                                             args_dev);
}

__device__ __forceinline__ bool dfl_better(float va, int ia, float vb, int ib) { return va > vb || (va == vb && ia < ib); }

// Grid (rows, kTopBlocks), block 256, dynamic LDS = chunk floats: top-16 of the block's chunk by (value desc,
// index asc), the order 16 rounds of a block argmax produce, but without rescanning the chunk per round.
//   phase A  wave w owns the sub-range [w * sub, (w + 1) * sub); lane l caches the best of its strided elements
//            (l, l + 32, ...). Per round: one 5-step butterfly picks the wave's best, its owner lane retires the
//            element (LDS -> sentinel) and rescans only its own ~sub / 32 elements. 16 rounds -> wave top-16.
//   phase B  wave 0 merges the 8 x 16 candidates the same way (4 per lane). One __syncthreads in total.
// dflash.hpp topk_chunk_ref models exactly this procedure (the CPU test checks it against topk_merge).
__global__ __launch_bounds__(256) void k_dfl_topk_partial(const float * __restrict__ logits, int32_t n, int32_t id_offset,
                                                          float * __restrict__ out_val, int32_t * __restrict__ out_id) {
    extern __shared__ float vals[];
    __shared__ float cv[8 * 16];
    __shared__ int ci[8 * 16];
    constexpr int kNb = 64;   // == dfl::kTopBlocks
    constexpr int kNone = 0x7fffffff;
    const int row = blockIdx.x, blk = blockIdx.y, tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    const int cs = (n + kNb - 1) / kNb;
    const int c0 = blk * cs, c1 = min(c0 + cs, n);
    for (int i = tid; i < cs; i += 256) {
        vals[i] = (c0 + i < c1) ? fmaxf(logits[static_cast<size_t>(row) * n + c0 + i], kDflNegBig) : kDflNegBig;
    }
    __syncthreads();

    const int sub = (cs + 7) / 8;
    const int a = min(wid * sub, cs), b = min(a + sub, cs);
    auto lane_best = [&](float & bv, int & bi) __attribute__((always_inline)) {
        bv = kDflNegBig;
        bi = kNone;
        for (int i = a + lane; i < b; i += 32) {
            const float v = vals[i];
            if (v > kDflNegBig && dfl_better(v, i, bv, bi)) { bv = v; bi = i; }
        }
    };
    auto wave_best = [](float & v, int & ix) __attribute__((always_inline)) {
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(v, off, 32);
            const int oi = __shfl_xor(ix, off, 32);
            if (dfl_better(ov, oi, v, ix)) { v = ov; ix = oi; }
        }
    };
    float bv;
    int bi;
    lane_best(bv, bi);
    for (int k = 0; k < 16; ++k) {
        float wv = bv;
        int wi = bi;
        wave_best(wv, wi);   // wave-uniform result
        if (!(wv > kDflNegBig)) {   // sub-range exhausted: pad the rest
            if (lane >= k && lane < 16) { cv[wid * 16 + lane] = kDflNegBig; ci[wid * 16 + lane] = -1; }
            break;
        }
        if (lane == 0) { cv[wid * 16 + k] = wv; ci[wid * 16 + k] = wi; }
        if (bi == wi) {   // the unique owner lane (indices are distinct)
            vals[wi] = kDflNegBig;
            lane_best(bv, bi);
        }
    }
    __syncthreads();
    if (wid != 0) return;

    float pv[4];
    int pi[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        pv[j] = cv[lane + 32 * j];
        pi[j] = ci[lane + 32 * j];
    }
    auto slot_best = [&](float & v, int & ix, int & sl) __attribute__((always_inline)) {
        v = kDflNegBig;
        ix = kNone;
        sl = -1;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            if (pv[j] > kDflNegBig && dfl_better(pv[j], pi[j], v, ix)) { v = pv[j]; ix = pi[j]; sl = j; }
    };
    int bs;
    slot_best(bv, bi, bs);
    const size_t o = (static_cast<size_t>(row) * kNb + blk) * 16;
    for (int k = 0; k < 16; ++k) {
        float wv = bv;
        int wi = bi;
        wave_best(wv, wi);
        if (!(wv > kDflNegBig)) {
            if (lane >= k && lane < 16) { out_val[o + lane] = kDflNegBig; out_id[o + lane] = -1; }
            break;
        }
        if (lane == 0) { out_val[o + k] = wv; out_id[o + k] = id_offset + c0 + wi; }
        if (bi == wi) {
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                if (j == bs) pv[j] = kDflNegBig;   // static register index (no scratch)
            slot_best(bv, bi, bs);
        }
    }
}

void launch_dfl_topk_partial(hipStream_t stream, const float * logits, int32_t rows, int32_t n, int32_t id_offset,
                             float * out_val, int32_t * out_id) {
    if (rows <= 0 || n <= 0) return;
    const int cs = (n + 63) / 64;
    k_dfl_topk_partial<<<dim3(rows, 64), dim3(256), static_cast<size_t>(cs) * sizeof(float), stream>>>(logits, n, id_offset, out_val, out_id);
}

// ---- TP2 head hand-off without a host round trip ----
// The drafter rank's stream: D2H of the head rows -> k_dfl_signal (flag = token, system scope). The other rank's
// stream, enqueued BEFORE the drafter body: k_dfl_wait (one lane spins on the mapped flag) -> H2D of the rows -> head.
// Stream order makes the D2H complete before the flag store and the H2D start after the wait.
__global__ void k_dfl_signal(int * flag, int token) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        __hip_atomic_store(flag, token, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ void k_dfl_wait(const int * flag, int token, int * err_word, uint64_t timeout_ticks) {
    if (threadIdx.x == 0) mg_spin_wait(flag, token, token, err_word, token, timeout_ticks);
}

void launch_dfl_signal(hipStream_t stream, int * flag_dev, int token) {
    k_dfl_signal<<<dim3(1), dim3(32), 0, stream>>>(flag_dev, token);
}

void launch_dfl_wait(hipStream_t stream, const int * flag_dev, int token, int * err_dev, uint64_t timeout_ticks) {
    k_dfl_wait<<<dim3(1), dim3(32), 0, stream>>>(flag_dev, token, err_dev, timeout_ticks);
}
