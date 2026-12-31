// src/core/ling_dspark.cu - inclusionAI Ling-3.3-flash official DSpark drafter (LingV3ForCausalLMDSparkMLA,
// STRATA_LING_DSPARK=<checkpoint dir>).  Three layers of bidirectional SWA-2048 absorbed MLA + 128-expert top-4 MoE
// over the target's post-layer residuals 55, 63 and 71; a shared target LM head, a rank-256 Markov chain and a
// confidence head propose up to 5 drafts (block_size 5) per window.  Dense weights stay BF16; the routed experts are
// loaded as Q8_0 (34 bytes per 32 values) so the checkpoint fits beside the target on a 32 GB card.
#include "glm_fast_state.hpp"
#include "strata/core/glm_model.hpp"
#include "strata/kernels/glm_fast.hpp"
#include "strata/kernels/ling_fitq2_dense.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/qtypes.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

namespace strata::core {

namespace gf = strata::kernels::glmf;

namespace {

constexpr int kL = 3, kB = 5, kH = 4096, kV = 157184, kMask = 156894;
constexpr int kHeads = 64, kQLora = 1536, kKvLora = 512, kQkNope = 128, kQkRope = 64, kVDim = 128;
constexpr int kQHead = kQkNope + kQkRope, kQDim = kHeads * kQHead, kKvW = kKvLora + kQkRope, kOutDim = kHeads * kVDim;
constexpr int kExperts = 128, kTopK = 4, kInter = 1280, kShared = 1280, kGroups = 8, kKeepGroups = 4;
constexpr int kWindow = 2048, kRing = 2176, kAbsorb = 8, kSplit = 8, kRank = 256;
constexpr float kEps = 1e-6f, kRoutedScale = 2.5f;
constexpr int kTapLayers[3] = {55, 63, 71};
constexpr int kTapW = 3 * kH;

struct Q8Block {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(Q8Block) == 34, "Q8_0 block is 34 bytes");
constexpr size_t kMatElems = (size_t) kInter * kH;
constexpr size_t kMatQ8 = kMatElems / 32 * sizeof(Q8Block);
constexpr size_t kExpertQ8 = 3 * kMatQ8;

struct alignas(16) PickPair {
    float val;
    int id;
    int pad0;
    int pad1;
};

struct LdMat {
    const void* w = nullptr;
    int type = gf::kTypeBF16;
};

struct LdLayer {
    float *in_norm = nullptr, *post_norm = nullptr;   // F32 [H]
    LdMat q_a, q_b, kv_a, g_proj, o_proj, router, sh_gate, sh_up, sh_down;
    const void *wk = nullptr, *wv = nullptr;           // BF16 [heads][nope|v][kv_lora] for the absorbed MLA
    float *q_a_norm = nullptr, *kv_a_norm = nullptr;   // F32
    float* expert_bias = nullptr;                      // device F32 [E]
    float bias_h[kExperts];
    uint8_t* experts = nullptr;                        // [E][3][kMatQ8] Q8_0 (BF16 checkpoint mode)
    LdMat eg[kExperts], eu[kExperts], ed[kExperts];    // routed experts (Q8_0 or FITQ)
    const strata::kernels::fitq::DenseWeight* kv_b_fq = nullptr;   // FITQ kv_b_proj before the wk/wv decode
};

struct LingDSparkState {
    FILE* fp = nullptr;
    uint64_t base = 0;
    size_t vram = 0;
    bool fq4 = false;
    std::unique_ptr<strata::kernels::fitq::DenseWeight[]> fq_store;
    int fq_n = 0, fq_cap = 0;
    LdMat target_proj;
    const void *markov_w1 = nullptr, *markov_w2 = nullptr;   // BF16 checkpoint mode
    const strata::kernels::fitq::DenseWeight *markov_w1_fq = nullptr, *markov_w2_fq = nullptr;
    float *W1_T = nullptr, *mvec = nullptr, *mkv_scores = nullptr;
    float *target_norm = nullptr, *final_norm = nullptr, *conf_w = nullptr, *conf_b = nullptr;
    float conf_bias_h = 0.0f;
    float *inv_freq = nullptr;
    LdLayer L[kL];
    uint16_t* ring[kL] = {};
    uint16_t *tok_taps = nullptr, *win_taps = nullptr, *prompt_taps = nullptr;
    float *tap_f32 = nullptr, *fcx = nullptr, *hctx = nullptr, *kv_raw = nullptr;
    // draft scratch
    float *x = nullptr, *normed = nullptr, *qa_in = nullptr, *qr = nullptr, *q_buf = nullptr, *kv = nullptr,
          *g_buf = nullptr, *vn = nullptr, *o_buf = nullptr, *moe_out = nullptr, *xf = nullptr, *mlog = nullptr,
          *gate_tmp = nullptr, *up_tmp = nullptr, *act_tmp = nullptr, *down_tmp = nullptr;
    float *qa = nullptr, *po = nullptr, *pm = nullptr, *pl = nullptr, *ol = nullptr, *logits = nullptr;
    float *conf_dev = nullptr;
    uint8_t *normed_q8 = nullptr, *act_q8 = nullptr;
    int* seq_dev = nullptr;
    PickPair* blk_pairs = nullptr;
    int n_vocab_blks = 0;
    std::vector<void*> allocs;
    // context and window
    int64_t ctx_lo = 0, ctx_end = 0, win_p0 = -1;
    int win_T = 0;
    uint64_t drafts = 0, commits = 0;
    double ms_draft = 0.0;
    bool prof = false;
};

static int tap_slot(int il) {
    for (int k = 0; k < 3; ++k)
        if (kTapLayers[k] == il) return k;
    return -1;
}

__device__ __forceinline__ uint16_t f32_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
__device__ __forceinline__ float bf16_f32(uint16_t b) { return __uint_as_float((uint32_t) b << 16); }
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__global__ void ld_bf16_to_f32_k(const uint16_t* __restrict__ src, float* __restrict__ dst, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] = bf16_f32(src[i]);
}

__global__ void ld_rmsnorm_k(const float* __restrict__ x, const float* __restrict__ w, float* __restrict__ out,
                             int rows, int n, float eps) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    __shared__ float red[32];
    const float* xr = x + (size_t) r * n;
    float* orow = out + (size_t) r * n;
    float ss = 0.0f;
    for (int i = tid; i < n; i += blockDim.x) ss += xr[i] * xr[i];
    ss = warp_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        ss = tid < (int) (blockDim.x >> 5) ? red[tid] : 0.0f;
        ss = warp_sum(ss);
        if (tid == 0) red[0] = rsqrtf(ss / (float) n + eps);
    }
    __syncthreads();
    const float inv = red[0];
    for (int i = tid; i < n; i += blockDim.x) orow[i] = xr[i] * inv * w[i];
}

__global__ void ld_add_rows_k(float* __restrict__ dst, const float* __restrict__ add, int64_t n) {
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (int64_t) gridDim.x * blockDim.x)
        dst[i] += add[i];
}
__global__ void ld_axpy_k(float* __restrict__ dst, const float* __restrict__ src, float a, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] += a * src[i];
}
__global__ void ld_swiglu_k(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ out, int n) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const float x = g[i];
        out[i] = (x / (1.0f + expf(-x))) * u[i];
    }
}

__global__ void ld_tap_copy_k(const float* __restrict__ src, int64_t src_stride, uint16_t* __restrict__ dst,
                              int rows, int E, int slot_off) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int64_t w = 3LL * E;
    for (int i = threadIdx.x; i < E; i += blockDim.x)
        dst[(size_t) r * w + slot_off + i] = f32_bf16(src[(size_t) r * src_stride + i]);
}

__global__ void ld_tap_sum_k(const float* __restrict__ rsrc, int64_t rs, const float* __restrict__ fsrc, int64_t fs,
                             uint16_t* __restrict__ dst, int rows, int E, int slot_off) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int64_t w = 3LL * E;
    for (int i = threadIdx.x; i < E; i += blockDim.x)
        dst[(size_t) r * w + slot_off + i] = f32_bf16(rsrc[(size_t) r * rs + i] + fsrc[(size_t) r * fs + i]);
}

// The latent's RMSNorm (512) and the key's RoPE (64), a row into the ring.
__global__ void ld_kv_ring_k(const float* __restrict__ raw, const float* __restrict__ norm_w,
                             const float* __restrict__ inv_freq, int rows, int64_t p0, uint16_t* __restrict__ ring,
                             int cap) {
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const float* x = raw + (size_t) r * kKvW;
    __shared__ float red[32];
    float ss = 0.0f;
    for (int i = tid; i < kKvLora; i += blockDim.x) ss += x[i] * x[i];
    ss = warp_sum(ss);
    if ((tid & 31) == 0) red[tid >> 5] = ss;
    __syncthreads();
    if (tid < 32) {
        ss = tid < (int) (blockDim.x >> 5) ? red[tid] : 0.0f;
        ss = warp_sum(ss);
        if (tid == 0) red[0] = rsqrtf(ss / (float) kKvLora + kEps);
    }
    __syncthreads();
    const int64_t pos = p0 + r;
    uint16_t* dst = ring + (size_t) ((pos % cap + cap) % cap) * kKvW;
    const float inv = red[0];
    for (int i = tid; i < kKvLora; i += blockDim.x) dst[i] = f32_bf16(x[i] * inv * norm_w[i]);
    if (tid < 32) {
        const int i = tid;
        const float ang = inv_freq[i] * (float) (double) pos;
        float s, c;
        sincosf(ang, &s, &c);
        const float x0 = x[kKvLora + 2 * i], x1 = x[kKvLora + 2 * i + 1];
        dst[kKvLora + 2 * i] = f32_bf16(x0 * c - x1 * s);
        dst[kKvLora + 2 * i + 1] = f32_bf16(x0 * s + x1 * c);
    }
}

__global__ void ld_absorb_k(const float* __restrict__ q, const uint16_t* __restrict__ wk, float* __restrict__ qa,
                            int rows, int heads) {
    const int h = blockIdx.x;
    const int c = threadIdx.x;
    if (h >= heads || c >= kKvLora) return;
    for (int r = 0; r < rows; ++r) {
        const float* qr = q + ((size_t) r * heads + h) * kQHead;
        float acc = 0.0f;
        const uint16_t* wcol = wk + (size_t) h * kQkNope * kKvLora + c;
        for (int k = 0; k < kQkNope; ++k) acc = fmaf(qr[k], bf16_f32(wcol[(size_t) k * kKvLora]), acc);
        qa[((size_t) r * heads + h) * kKvW + c] = acc;
    }
}

__global__ void ld_expand_k(const float* __restrict__ ol, const uint16_t* __restrict__ wv, float* __restrict__ vn,
                            int rows, int heads) {
    const int h = blockIdx.x;
    if (h >= heads) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nw = blockDim.x >> 5;
    const int total = rows * kVDim;
    for (int idx = warp; idx < total; idx += nw) {
        const int r = idx / kVDim, c = idx % kVDim;
        const float* orow = ol + ((size_t) r * heads + h) * kKvLora;
        const uint16_t* wrow = wv + ((size_t) h * kVDim + c) * kKvLora;
        float acc = 0.0f;
        for (int k = lane; k < kKvLora; k += 32) acc = fmaf(orow[k], bf16_f32(wrow[k]), acc);
        acc = warp_sum(acc);
        if (lane == 0) vn[((size_t) r * heads + h) * kVDim + c] = acc;
    }
}

__global__ void ld_rope_k(const float* __restrict__ x, int xs, int xh, float* __restrict__ out, int os, int oh,
                          int rows, int heads, const float* __restrict__ inv_freq, int pos0) {
    const int r = blockIdx.x, h = blockIdx.y, i = threadIdx.x;
    if (r >= rows || h >= heads || i >= 32) return;
    const float ang = inv_freq[i] * (float) (pos0 + r);
    float s, c;
    sincosf(ang, &s, &c);
    const float* src = x + (size_t) r * xs + (size_t) h * xh + 2 * i;
    const float x0 = src[0], x1 = src[1];
    float* dst = out + (size_t) r * os + (size_t) h * oh + 2 * i;
    dst[0] = x0 * c - x1 * s;
    dst[1] = x0 * s + x1 * c;
}

__global__ void ld_mla_attn_k(const float* __restrict__ qa, const uint16_t* __restrict__ ring,
                              float* __restrict__ po, float* __restrict__ pm, float* __restrict__ pl, int rows,
                              int heads, int lo, int hi, int cap, int splits, float scale) {
    const int h = blockIdx.x, sp = blockIdx.y, r = blockIdx.z;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (h >= heads || sp >= splits || r >= rows) return;
    __shared__ float sq[576];
    __shared__ float wsum[8];
    __shared__ float sh_s;
    const float* qp = qa + ((size_t) r * heads + h) * 576;
    sq[tid] = qp[tid];
    sq[tid + 256] = qp[tid + 256];
    if (tid < 64) sq[512 + tid] = qp[512 + tid];
    __syncthreads();
    const int n_keys = hi > lo ? hi - lo : 0;
    const int chunk = (n_keys + splits - 1) / splits;
    const int k0 = lo + sp * chunk;
    const int k1 = (k0 + chunk < hi) ? (k0 + chunk) : hi;
    float m = -INFINITY, l = 0.0f, o0 = 0.0f, o1 = 0.0f;
    for (int k = k0; k < k1; ++k) {
        const uint16_t* kp = ring + (size_t) ((k % cap + cap) % cap) * 576;
        const float kv0 = bf16_f32(kp[tid]);
        const float kv1 = bf16_f32(kp[tid + 256]);
        float p = fmaf(sq[tid], kv0, sq[tid + 256] * kv1);
        if (tid < 64) p = fmaf(sq[512 + tid], bf16_f32(kp[512 + tid]), p);
        p = warp_sum(p);
        if (lane == 0) wsum[warp] = p;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) tot += wsum[w];
            sh_s = tot * scale;
        }
        __syncthreads();
        const float s = sh_s;
        const float nm = fmaxf(m, s);
        const float a = (m == -INFINITY) ? 0.0f : expf(m - nm);
        const float b = expf(s - nm);
        o0 = o0 * a + b * kv0;
        o1 = o1 * a + b * kv1;
        l = l * a + b;
        m = nm;
    }
    const size_t pidx = ((size_t) r * heads + h) * splits + sp;
    if (tid == 0) {
        pm[pidx] = m;
        pl[pidx] = l;
    }
    float* op = po + pidx * 512;
    op[tid] = o0;
    op[tid + 256] = o1;
}

__global__ void ld_mla_merge_k(const float* __restrict__ po, const float* __restrict__ pm,
                               const float* __restrict__ pl, float* __restrict__ ol, int rows, int heads, int splits) {
    const int h = blockIdx.x, r = blockIdx.y, tid = threadIdx.x;
    if (h >= heads || r >= rows) return;
    const size_t base = ((size_t) r * heads + h) * splits;
    float gm = -INFINITY;
    for (int s = 0; s < splits; ++s)
        if (pl[base + s] > 0.0f) gm = fmaxf(gm, pm[base + s]);
    float gl = 0.0f, a0 = 0.0f, a1 = 0.0f;
    for (int s = 0; s < splits; ++s) {
        const float ls = pl[base + s];
        if (ls <= 0.0f) continue;
        const float w = expf(pm[base + s] - gm);
        gl += ls * w;
        const float* op = po + (base + s) * 512;
        a0 += op[tid] * w;
        a1 += op[tid + 256] * w;
    }
    const float inv = gl > 0.0f ? 1.0f / gl : 0.0f;
    float* dst = ol + ((size_t) r * heads + h) * 512;
    dst[tid] = a0 * inv;
    dst[tid + 256] = a1 * inv;
}

__global__ void ld_gate_k(float* __restrict__ vn, const float* __restrict__ g, int rows, int heads, int dv) {
    const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
    if (r >= rows || h >= heads || d >= dv) return;
    const float z = g[r * heads + h];
    const float s = 1.0f / (1.0f + expf(-z));
    vn[((size_t) r * heads + h) * dv + d] *= s;
}

__device__ __forceinline__ bool ld_better(float v, int id, float bv, int bi) {
    return (v > bv) || (v == bv && id < bi);
}

// FQ4 drafter helpers: decode kv_b_proj [16384,512] (W^T [512][16384]) into per-head wk/wv BF16,
// gather a row of decoded W1^T [256][V], Markov argmax of W2*x + logits, and the FQ4 confidence head.
__global__ void ld_kvb_split_k(const float* __restrict__ yt, uint16_t* __restrict__ wk, uint16_t* __restrict__ wv) {
    const int j = blockIdx.x;
    for (int n = threadIdx.x; n < kHeads * (kQkNope + kVDim); n += blockDim.x) {
        const float v = yt[(size_t) j * (kHeads * (kQkNope + kVDim)) + n];
        const int h = n >> 8, inner = n & 255;
        if (inner < kQkNope)
            wk[((size_t) h * kQkNope + inner) * kKvLora + j] = f32_bf16(v);
        else
            wv[((size_t) h * kVDim + (inner - kQkNope)) * kKvLora + j] = f32_bf16(v);
    }
}

__global__ void ld_gather_k(const float* __restrict__ w1t, const int* __restrict__ seq, int step,
                            float* __restrict__ out, int rank, int V) {
    const int prev = seq[step];
    for (int j = threadIdx.x; j < rank; j += blockDim.x) out[j] = w1t[(size_t) j * V + prev];
}

__global__ void __launch_bounds__(256) ld_argmax_add_k(const float* __restrict__ scores,
                                                       const float* __restrict__ logits, int* __restrict__ out, int V) {
    __shared__ float sv[8];
    __shared__ int si[8];
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = tid; i < V; i += 256) {
        const float v = scores[i] + logits[i];
        if (ld_better(v, i, bv, bi)) { bv = v; bi = i; }
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ld_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; }
    __syncthreads();
    if (tid == 0) {
        float rv = -INFINITY;
        int ri = 0x7fffffff;
#pragma unroll
        for (int w = 0; w < 8; ++w)
            if (ld_better(sv[w], si[w], rv, ri)) { rv = sv[w]; ri = si[w]; }
        out[0] = ri;
    }
}

__global__ void __launch_bounds__(256) ld_conf_fq_k(const float* __restrict__ xf, const float* __restrict__ w1t,
                                                    const int* __restrict__ seq, const float* __restrict__ cw,
                                                    float cb, float* __restrict__ out_conf, int hidden, int rank,
                                                    int V, int steps) {
    const int s = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (s >= steps) return;
    __shared__ float wsum[8];
    const float* hrow = xf + (size_t) s * hidden;
    float acc = 0.0f;
    for (int j = tid; j < hidden; j += 256) acc = fmaf(hrow[j], cw[j], acc);
    const int prev = seq[s];
    for (int j = tid; j < rank; j += 256) acc = fmaf(w1t[(size_t) j * V + prev], cw[hidden + j], acc);
    acc = warp_sum(acc);
    if (lane == 0) wsum[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = cb;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += wsum[w];
        const float p = isfinite(tot) ? fminf(fmaxf(1.0f / (1.0f + expf(-tot)), 0.001f), 0.999f) : 0.5f;
        out_conf[s] = p;
    }
}

__global__ void __launch_bounds__(256) ld_markov_top1_k(const float* __restrict__ logits,
                                                        const uint16_t* __restrict__ w1,
                                                        const uint16_t* __restrict__ w2, const int* __restrict__ seq,
                                                        PickPair* __restrict__ blk_pairs, int vocab, int step) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ float sh_w1[256];
    __shared__ PickPair w_best[8];
    const int prev = seq[step];
    sh_w1[tid] = bf16_f32(w1[(size_t) prev * 256 + tid]);
    __syncthreads();
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    const int v_base = blockIdx.x * 64 + warp * 8;
    const float* sw = sh_w1 + lane * 8;
    for (int j = 0; j < 8; ++j) {
        const int v = v_base + j;
        if (v >= vocab) break;
        const uint16_t* wr = w2 + (size_t) v * 256 + lane * 8;
        float dot = 0.0f;
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) dot = fmaf(bf16_f32(wr[jj]), sw[jj], dot);
        dot = warp_sum(dot);
        if (lane == 0) {
            const float s = logits[(size_t) step * vocab + v] + dot;
            if (ld_better(s, v, bv, bi)) {
                bv = s;
                bi = v;
            }
        }
    }
    if (lane == 0) w_best[warp] = {bv, bi, 0, 0};
    __syncthreads();
    if (tid == 0) {
        float rv = -INFINITY;
        int ri = 0x7fffffff;
#pragma unroll
        for (int w = 0; w < 8; ++w)
            if (ld_better(w_best[w].val, w_best[w].id, rv, ri)) {
                rv = w_best[w].val;
                ri = w_best[w].id;
            }
        blk_pairs[blockIdx.x] = {rv, ri, 0, 0};
    }
}

__global__ void __launch_bounds__(256) ld_pick_merge_k(const PickPair* __restrict__ in_pairs, int count,
                                                       PickPair* __restrict__ out_pair, int* __restrict__ seq_out,
                                                       int step) {
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ PickPair w_best[8];
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = tid; i < count; i += 256) {
        const PickPair p = in_pairs[i];
        if (ld_better(p.val, p.id, bv, bi)) {
            bv = p.val;
            bi = p.id;
        }
    }
#pragma unroll
    for (int o = 16; o >= 1; o >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
        const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ld_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if (lane == 0) w_best[warp] = {bv, bi, 0, 0};
    __syncthreads();
    if (tid == 0) {
        float rv = -INFINITY;
        int ri = 0x7fffffff;
#pragma unroll
        for (int w = 0; w < 8; ++w)
            if (ld_better(w_best[w].val, w_best[w].id, rv, ri)) {
                rv = w_best[w].val;
                ri = w_best[w].id;
            }
        if (out_pair != nullptr) out_pair[0] = {rv, ri, 0, 0};
        if (seq_out != nullptr) seq_out[step + 1] = ri;
    }
}

__global__ void __launch_bounds__(256) ld_conf_k(const float* __restrict__ xf, const uint16_t* __restrict__ w1,
                                                 const int* __restrict__ seq, const float* __restrict__ cw, float cb,
                                                 float* __restrict__ out_conf, int hidden, int rank, int with_markov,
                                                 int steps) {
    const int s = blockIdx.x, tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    if (s >= steps) return;
    __shared__ float wsum[8];
    const float* hrow = xf + (size_t) s * hidden;
    float acc = 0.0f;
    for (int j = tid; j < hidden; j += 256) acc = fmaf(hrow[j], cw[j], acc);
    if (with_markov != 0) {
        const int prev = seq[s];
        const uint16_t* erow = w1 + (size_t) prev * rank;
        for (int j = tid; j < rank; j += 256) acc = fmaf(bf16_f32(erow[j]), cw[hidden + j], acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) wsum[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = cb;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += wsum[w];
        const float p = isfinite(tot) ? fminf(fmaxf(1.0f / (1.0f + expf(-tot)), 0.001f), 0.999f) : 0.5f;
        out_conf[s] = p;
    }
}

// ---- host helpers ----
uint16_t f32_to_f16_bits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t e = (int32_t) ((u >> 23) & 0xffu) - 127 + 15;
    uint32_t m = u & 0x7fffffu;
    if (e <= 0) {
        if (e < -10) return (uint16_t) sign;
        m |= 0x800000u;
        const uint32_t sh = (uint32_t) (14 - e);
        const uint32_t v = (m + (1u << (sh - 1))) >> sh;
        return (uint16_t) (sign | v);
    }
    if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    m = (m + 0x1000u) >> 13;
    if (m == 1024u) {
        m = 0;
        ++e;
        if (e >= 31) return (uint16_t) (sign | 0x7c00u);
    }
    return (uint16_t) (sign | ((uint32_t) e << 10) | m);
}

float bf16_to_f32_host(uint16_t b) {
    uint32_t u = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

std::string read_file_text(const std::string& path, bool& ok) {
    ok = false;
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return {};
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (n < 0 || n > (64 << 20)) {
        std::fclose(f);
        return {};
    }
    std::string s((size_t) n, '\0');
    if (n > 0 && std::fread(&s[0], 1, (size_t) n, f) != (size_t) n) {
        std::fclose(f);
        return {};
    }
    std::fclose(f);
    ok = true;
    return s;
}

struct STen {
    std::string dtype;
    std::vector<long long> shape;
    uint64_t off = 0, end = 0;
};

bool parse_sten(const std::string& hdr, const std::string& name, STen& t, std::string& err) {
    const std::string key = "\"" + name + "\"";
    size_t p = hdr.find(key);
    if (p == std::string::npos) {
        err = "dspark: tensor " + name + " is missing";
        return false;
    }
    p = hdr.find('{', p + key.size());
    if (p == std::string::npos) {
        err = "dspark: tensor " + name + " has no entry";
        return false;
    }
    const size_t e = hdr.find('}', p);
    if (e == std::string::npos) {
        err = "dspark: tensor " + name + " entry is broken";
        return false;
    }
    const std::string body = hdr.substr(p, e - p + 1);
    const auto get_str = [&](const char* k, std::string& out) {
        const size_t a = body.find(k);
        if (a == std::string::npos) return false;
        const size_t q0 = body.find('"', a + std::strlen(k));
        if (q0 == std::string::npos) return false;
        const size_t q1 = body.find('"', q0 + 1);
        if (q1 == std::string::npos) return false;
        out = body.substr(q0 + 1, q1 - q0 - 1);
        return true;
    };
    if (!get_str("\"dtype\"", t.dtype)) {
        err = "dspark: tensor " + name + " has no dtype";
        return false;
    }
    const size_t sa = body.find("\"shape\"");
    if (sa == std::string::npos) {
        err = "dspark: tensor " + name + " has no shape";
        return false;
    }
    const size_t l0 = body.find('[', sa), l1 = body.find(']', l0);
    if (l0 == std::string::npos || l1 == std::string::npos) {
        err = "dspark: tensor " + name + " shape is broken";
        return false;
    }
    t.shape.clear();
    {
        const std::string s = body.substr(l0 + 1, l1 - l0 - 1);
        size_t at = 0;
        while (at < s.size()) {
            while (at < s.size() && (s[at] == ' ' || s[at] == ',')) ++at;
            if (at >= s.size()) break;
            char* endp = nullptr;
            const long long v = std::strtoll(s.c_str() + at, &endp, 10);
            if (endp == s.c_str() + at) break;
            t.shape.push_back(v);
            at = (size_t) (endp - s.c_str());
        }
    }
    const size_t oa = body.find("\"data_offsets\"");
    if (oa == std::string::npos) {
        err = "dspark: tensor " + name + " has no data_offsets";
        return false;
    }
    const size_t b0 = body.find('[', oa), b1 = body.find(']', b0);
    if (b0 == std::string::npos || b1 == std::string::npos) {
        err = "dspark: tensor " + name + " offsets are broken";
        return false;
    }
    unsigned long long a = 0, b = 0;
    if (std::sscanf(body.substr(b0 + 1, b1 - b0 - 1).c_str(), " %llu , %llu", &a, &b) != 2) {
        err = "dspark: tensor " + name + " offsets are broken";
        return false;
    }
    t.off = (uint64_t) a;
    t.end = (uint64_t) b;
    return true;
}

long long shape_numel(const STen& t) {
    long long n = 1;
    for (long long v : t.shape) n *= v;
    return n;
}

bool read_tensor_raw(FILE* f, uint64_t base, const STen& t, std::vector<uint8_t>& buf) {
    buf.resize((size_t) (t.end - t.off));
    if (fseeko(f, (off_t) (base + t.off), SEEK_SET) != 0) return false;
    return buf.empty() || std::fread(buf.data(), 1, buf.size(), f) == buf.size();
}

void ld_bf16_to_f32_host(const uint8_t* src, float* dst, size_t n) {
    const auto* b = (const uint16_t*) src;
    for (size_t i = 0; i < n; ++i) dst[i] = bf16_to_f32_host(b[i]);
}

void ld_quantize_q8_host(const uint16_t* src, Q8Block* dst, size_t n) {
    for (size_t i = 0; i < n; i += 32) {
        float v[32];
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            v[j] = bf16_to_f32_host(src[i + j]);
            amax = fmaxf(amax, fabsf(v[j]));
        }
        const float d = amax / 127.0f;
        const float id = d > 0.0f ? 1.0f / d : 0.0f;
        Q8Block& b = dst[i / 32];
        b.d = f32_to_f16_bits(d);
        for (int j = 0; j < 32; ++j) {
            float q = nearbyintf(v[j] * id);
            q = fminf(127.0f, fmaxf(-127.0f, q));
            b.qs[j] = (int8_t) (int) q;
        }
    }
}

bool ld_better_host(float v, int id, float bv, int bi) {
    return (v > bv) || (v == bv && id < bi);
}

void ld_route_row(const float* logits, const float* bias, int picks[kTopK], float wts[kTopK]) {
    float x[kExperts], v[kExperts];
    for (int e = 0; e < kExperts; ++e) {
        x[e] = 1.0f / (1.0f + std::exp(-logits[e]));
        v[e] = x[e] + bias[e];
        if (std::isnan(v[e])) v[e] = -INFINITY;
    }
    const int gs = kExperts / kGroups;
    float gsc[kGroups];
    for (int g = 0; g < kGroups; ++g) {
        float a = -INFINITY, b = -INFINITY;
        for (int j = 0; j < gs; ++j) {
            const float z = v[g * gs + j];
            if (z > a) {
                b = a;
                a = z;
            } else if (z > b) {
                b = z;
            }
        }
        gsc[g] = a + b;
    }
    bool kept[kGroups] = {};
    for (int k = 0; k < kKeepGroups; ++k) {
        int best = -1;
        for (int g = 0; g < kGroups; ++g) {
            if (kept[g]) continue;
            if (best < 0 || gsc[g] > gsc[best]) best = g;
        }
        if (best >= 0) kept[best] = true;
    }
    for (int e = 0; e < kExperts; ++e)
        if (!kept[e / gs]) v[e] = -INFINITY;
    float sum = 0.0f;
    for (int k = 0; k < kTopK; ++k) {
        int be = -1;
        for (int e = 0; e < kExperts; ++e) {
            if (be < 0 || ld_better_host(v[e], e, v[be], be)) be = e;
        }
        picks[k] = be;
        wts[k] = x[be];
        sum += x[be];
        if (be >= 0) v[be] = -INFINITY;
    }
    for (int k = 0; k < kTopK; ++k) wts[k] = (wts[k] / (sum + 1e-20f)) * kRoutedScale;
}

bool ld_dev_alloc(LingDSparkState* D, size_t bytes, void** out) {
    void* p = nullptr;
    if (cudaMalloc(&p, bytes != 0 ? bytes : 1) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    *out = p;
    D->allocs.push_back(p);
    D->vram += bytes;
    return true;
}

bool ld_alloc_scratch(LingDSparkState* D, std::string& err) {
    const auto alloc_dev = [&](size_t n, void** p) { return ld_dev_alloc(D, n, p); };
    bool ok2 = true;
    for (int li = 0; li < kL && ok2; ++li)
        ok2 = alloc_dev((size_t) kRing * kKvW * sizeof(uint16_t), (void**) &D->ring[li]);
    ok2 = ok2 && alloc_dev((size_t) 3 * kH * sizeof(uint16_t), (void**) &D->tok_taps);
    ok2 = ok2 && alloc_dev((size_t) 8 * kTapW * sizeof(uint16_t), (void**) &D->win_taps);
    ok2 = ok2 && alloc_dev((size_t) kWindow * kTapW * sizeof(uint16_t), (void**) &D->prompt_taps);
    ok2 = ok2 && alloc_dev((size_t) kAbsorb * kTapW * sizeof(float), (void**) &D->tap_f32);
    ok2 = ok2 && alloc_dev((size_t) kAbsorb * kH * sizeof(float), (void**) &D->fcx);
    ok2 = ok2 && alloc_dev((size_t) kAbsorb * kH * sizeof(float), (void**) &D->hctx);
    ok2 = ok2 && alloc_dev((size_t) kAbsorb * kKvW * sizeof(float), (void**) &D->kv_raw);
    const auto af = [&](float** p, size_t n) { ok2 = ok2 && alloc_dev(n * sizeof(float), (void**) p); };
    af(&D->x, (size_t) kB * kH);
    af(&D->normed, (size_t) kB * kH);
    af(&D->qa_in, (size_t) kB * kQLora);
    af(&D->qr, (size_t) kB * kQLora);
    af(&D->q_buf, (size_t) kB * kQDim);
    af(&D->kv, (size_t) kB * kKvW);
    af(&D->g_buf, (size_t) kB * kHeads);
    af(&D->vn, (size_t) kB * kOutDim);
    af(&D->o_buf, (size_t) kB * kH);
    af(&D->moe_out, (size_t) kB * kH);
    af(&D->xf, (size_t) kB * kH);
    af(&D->mlog, (size_t) kB * kExperts);
    af(&D->gate_tmp, (size_t) kB * kInter);
    af(&D->up_tmp, (size_t) kB * kInter);
    af(&D->act_tmp, (size_t) kB * kInter);
    af(&D->down_tmp, (size_t) kH);
    af(&D->qa, (size_t) kB * kHeads * kKvW);
    af(&D->po, (size_t) kB * kHeads * kSplit * kKvLora);
    af(&D->pm, (size_t) kB * kHeads * kSplit);
    af(&D->pl, (size_t) kB * kHeads * kSplit);
    af(&D->ol, (size_t) kB * kHeads * kKvLora);
    af(&D->logits, (size_t) kB * kV);
    af(&D->conf_dev, (size_t) kB);
    ok2 = ok2 && alloc_dev((size_t) kB * (kH / 32) * 36, (void**) &D->normed_q8);
    ok2 = ok2 && alloc_dev((size_t) (kInter / 32) * 36, (void**) &D->act_q8);
    ok2 = ok2 && alloc_dev((size_t) (kB + 1) * sizeof(int), (void**) &D->seq_dev);
    D->n_vocab_blks = (kV + 63) / 64;
    ok2 = ok2 && alloc_dev((size_t) D->n_vocab_blks * sizeof(PickPair), (void**) &D->blk_pairs);
    if (!ok2) {
        err = "ling dspark: scratch allocation failed";
        return false;
    }
    return true;
}

}  // namespace

bool Glm5Model::lingd_load(std::string& err) {
    const char* env = std::getenv("STRATA_LING_DSPARK");
    if (env == nullptr || env[0] == '\0') return true;
    if (!g_.ling || !g_.ling_csa || g_.n_embd != kH || g_.n_vocab != kV || g_.n_layers != 72) {
        err = "ling dspark: only Ling-3.3-flash (hidden 4096, vocab 157184, 72 layers) is supported";
        return false;
    }
    if (lingd_ != nullptr) return true;
    std::string dir = env;
    if (dir.size() > 15 && dir.substr(dir.size() - 15) == ".safetensors") {
        const size_t sl = dir.find_last_of("/\\");
        if (sl != std::string::npos) dir = dir.substr(0, sl);
    }
    {
        FILE* mf = std::fopen((dir + "/fitq_manifest.json").c_str(), "rb");
        if (mf != nullptr) {
            std::fclose(mf);
            return lingd_load_fq4(dir, err);
        }
    }
    bool ok = false;
    const std::string cfg = read_file_text(dir + "/config.json", ok);
    if (!ok) {
        err = "ling dspark: cannot read " + dir + "/config.json";
        return false;
    }
    std::string cfg_ns;
    for (char c : cfg)
        if (c != ' ' && c != '\n' && c != '\r' && c != '\t') cfg_ns += c;
    if (cfg_ns.find("LingV3ForCausalLMDSparkMLA") == std::string::npos ||
        cfg_ns.find("\"block_size\":5,") == std::string::npos ||
        cfg_ns.find("\"mask_token_id\":156894,") == std::string::npos ||
        cfg_ns.find("\"target_layer_ids\":[55,63,71]") == std::string::npos ||
        cfg_ns.find("\"markov_rank\":256,") == std::string::npos ||
        cfg_ns.find("\"num_experts\":128,") == std::string::npos ||
        cfg_ns.find("\"num_experts_per_tok\":4,") == std::string::npos) {
        err = "ling dspark: " + dir + " is not the official Ling-3.3-flash DSpark checkpoint";
        return false;
    }
    const std::string path = dir + "/draft_model.safetensors";
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "ling dspark: cannot open " + path;
        return false;
    }
    uint8_t hlen[8];
    if (std::fread(hlen, 1, 8, f) != 8) {
        std::fclose(f);
        err = "ling dspark: header read failed";
        return false;
    }
    uint64_t hl = 0;
    for (int i = 7; i >= 0; --i) hl = (hl << 8) | hlen[i];
    if (hl == 0 || hl > (64ull << 20)) {
        std::fclose(f);
        err = "ling dspark: bad safetensors header size";
        return false;
    }
    std::string hdr((size_t) hl, '\0');
    if (std::fread(&hdr[0], 1, (size_t) hl, f) != (size_t) hl) {
        std::fclose(f);
        err = "ling dspark: header read failed";
        return false;
    }
    auto* D = new LingDSparkState();
    D->fp = f;
    D->base = 8 + hl;
    D->prof = std::getenv("STRATA_LING_DSPARK_PROF") != nullptr;
    auto alloc_dev = [&](size_t bytes, void** out) -> bool { return ld_dev_alloc(D, bytes, out); };
    auto get = [&](const std::string& name, STen& t) -> bool {
        std::string e;
        if (!parse_sten(hdr, name, t, e)) {
            err = e;
            return false;
        }
        return true;
    };
    auto load_bf16_mat = [&](const std::string& name, long long nelem, const void** out) -> bool {
        STen t;
        if (!get("dspark." + name, t)) return false;
        if (t.dtype != "BF16" || shape_numel(t) != nelem) {
            err = "ling dspark: tensor " + name + " is not BF16 [" + std::to_string(nelem) + "]";
            return false;
        }
        std::vector<uint8_t> buf;
        if (!read_tensor_raw(f, D->base, t, buf)) {
            err = "ling dspark: read failed for " + name;
            return false;
        }
        void* p = nullptr;
        if (!alloc_dev(buf.size(), &p)) {
            err = "ling dspark: out of VRAM at " + name;
            return false;
        }
        if (cudaMemcpy(p, buf.data(), buf.size(), cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            err = "ling dspark: upload failed for " + name;
            return false;
        }
        *out = p;
        return true;
    };
    auto load_f32_vec = [&](const std::string& name, long long nelem, float** out) -> bool {
        STen t;
        if (!get("dspark." + name, t)) return false;
        if (shape_numel(t) != nelem || (t.dtype != "BF16" && t.dtype != "F32")) {
            err = "ling dspark: tensor " + name + " has the wrong type or shape";
            return false;
        }
        std::vector<uint8_t> buf;
        if (!read_tensor_raw(f, D->base, t, buf)) {
            err = "ling dspark: read failed for " + name;
            return false;
        }
        std::vector<float> h((size_t) nelem);
        if (t.dtype == "BF16")
            ld_bf16_to_f32_host(buf.data(), h.data(), h.size());
        else
            std::memcpy(h.data(), buf.data(), std::min(buf.size(), h.size() * 4));
        float* p = nullptr;
        if (!alloc_dev(h.size() * 4, (void**) &p)) {
            err = "ling dspark: out of VRAM at " + name;
            return false;
        }
        if (cudaMemcpy(p, h.data(), h.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaGetLastError();
            err = "ling dspark: upload failed for " + name;
            return false;
        }
        *out = p;
        return true;
    };
    if (!load_bf16_mat("target_proj.weight", (long long) kH * kTapW, &D->target_proj.w)) goto bad;
    if (!load_f32_vec("target_norm.weight", kH, &D->target_norm)) goto bad;
    if (!load_f32_vec("final_layernorm.weight", kH, &D->final_norm)) goto bad;
    if (!load_bf16_mat("markov_head.markov_w1.weight", (long long) kV * kRank, &D->markov_w1)) goto bad;
    if (!load_bf16_mat("markov_head.markov_w2.weight", (long long) kV * kRank, &D->markov_w2)) goto bad;
    if (!load_f32_vec("confidence_head.proj.weight", kH + kRank, &D->conf_w)) goto bad;
    if (!load_f32_vec("confidence_head.proj.bias", 1, &D->conf_b)) goto bad;
    cudaMemcpy(&D->conf_bias_h, D->conf_b, sizeof(float), cudaMemcpyDeviceToHost);
    {
        float inv[32];
        for (int i = 0; i < 32; ++i) inv[i] = (float) std::pow(20000000.0, -2.0 * (double) i / 64.0);
        if (!alloc_dev(sizeof inv, (void**) &D->inv_freq)) {
            err = "ling dspark: inv_freq";
            goto bad;
        }
        cudaMemcpy(D->inv_freq, inv, sizeof inv, cudaMemcpyHostToDevice);
    }
    for (int li = 0; li < kL; ++li) {
        LdLayer& L = D->L[li];
        const std::string lp = "layers." + std::to_string(li) + ".";
        if (!load_f32_vec(lp + "input_layernorm.weight", kH, &L.in_norm)) goto bad;
        if (!load_f32_vec(lp + "post_attention_layernorm.weight", kH, &L.post_norm)) goto bad;
        if (!load_bf16_mat(lp + "attention.q_a_proj.weight", (long long) kQLora * kH, &L.q_a.w)) goto bad;
        if (!load_f32_vec(lp + "attention.q_a_layernorm.weight", kQLora, &L.q_a_norm)) goto bad;
        if (!load_bf16_mat(lp + "attention.q_b_proj.weight", (long long) kQDim * kQLora, &L.q_b.w)) goto bad;
        if (!load_bf16_mat(lp + "attention.kv_a_proj_with_mqa.weight", (long long) kKvW * kH, &L.kv_a.w)) goto bad;
        if (!load_f32_vec(lp + "attention.kv_a_layernorm.weight", kKvLora, &L.kv_a_norm)) goto bad;
        if (!load_bf16_mat(lp + "attention.g_proj.weight", (long long) kHeads * kH, &L.g_proj.w)) goto bad;
        if (!load_bf16_mat(lp + "attention.dense.weight", (long long) kH * kOutDim, &L.o_proj.w)) goto bad;
        if (!load_bf16_mat(lp + "mlp.gate.weight", (long long) kExperts * kH, &L.router.w)) goto bad;
        if (!load_f32_vec(lp + "mlp.gate.expert_bias", kExperts, &L.expert_bias)) goto bad;
        cudaMemcpy(L.bias_h, L.expert_bias, sizeof L.bias_h, cudaMemcpyDeviceToHost);
        if (!load_bf16_mat(lp + "mlp.shared_experts.gate_proj.weight", (long long) kShared * kH, &L.sh_gate.w)) goto bad;
        if (!load_bf16_mat(lp + "mlp.shared_experts.up_proj.weight", (long long) kShared * kH, &L.sh_up.w)) goto bad;
        if (!load_bf16_mat(lp + "mlp.shared_experts.down_proj.weight", (long long) kH * kShared, &L.sh_down.w)) goto bad;
        // absorb: kv_b_proj [heads][nope | v][kv_lora] -> wk [heads][nope][lw], wv [heads][v][lw]
        {
            STen t;
            if (!get("dspark." + lp + "attention.kv_b_proj.weight", t)) goto bad;
            if (t.dtype != "BF16" || shape_numel(t) != (long long) kHeads * (kQkNope + kVDim) * kKvLora) {
                err = "ling dspark: kv_b_proj shape";
                goto bad;
            }
            std::vector<uint8_t> buf;
            if (!read_tensor_raw(f, D->base, t, buf)) {
                err = "ling dspark: read kv_b_proj";
                goto bad;
            }
            const uint16_t* src = (const uint16_t*) buf.data();
            std::vector<uint16_t> wk((size_t) kHeads * kQkNope * kKvLora), wv((size_t) kHeads * kVDim * kKvLora);
            for (int h = 0; h < kHeads; ++h) {
                const uint16_t* hrow = src + (size_t) h * (kQkNope + kVDim) * kKvLora;
                std::memcpy(wk.data() + (size_t) h * kQkNope * kKvLora, hrow,
                            (size_t) kQkNope * kKvLora * sizeof(uint16_t));
                std::memcpy(wv.data() + (size_t) h * kVDim * kKvLora, hrow + (size_t) kQkNope * kKvLora,
                            (size_t) kVDim * kKvLora * sizeof(uint16_t));
            }
            void *pw = nullptr, *pv = nullptr;
            if (!alloc_dev(wk.size() * 2, &pw) || !alloc_dev(wv.size() * 2, &pv)) {
                err = "ling dspark: out of VRAM at wk/wv";
                goto bad;
            }
            cudaMemcpy(pw, wk.data(), wk.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(pv, wv.data(), wv.size() * 2, cudaMemcpyHostToDevice);
            L.wk = pw;
            L.wv = pv;
        }
        // routed experts as Q8_0 into one contiguous blob [E][gate | up | down]
        {
            if (!alloc_dev((size_t) kExperts * kExpertQ8, (void**) &L.experts)) {
                err = "ling dspark: out of VRAM at the expert blob";
                goto bad;
            }
            std::vector<uint8_t> raw;
            std::vector<Q8Block> q(kMatElems / 32);
            for (int e = 0; e < kExperts; ++e) {
                uint8_t* dst = L.experts + (size_t) e * kExpertQ8;
                const char* parts[3] = {"mlp.experts.%d.gate_proj.weight", "mlp.experts.%d.up_proj.weight",
                                        "mlp.experts.%d.down_proj.weight"};
                for (int pi = 0; pi < 3; ++pi) {
                    char nm[128];
                    std::snprintf(nm, sizeof nm, parts[pi], e);
                    STen t;
                    if (!get("dspark." + lp + nm, t)) goto bad;
                    if (t.dtype != "BF16" || shape_numel(t) != (long long) kMatElems) {
                        err = "ling dspark: expert shape " + std::string(nm);
                        goto bad;
                    }
                    if (!read_tensor_raw(f, D->base, t, raw)) {
                        err = "ling dspark: read " + std::string(nm);
                        goto bad;
                    }
                    ld_quantize_q8_host((const uint16_t*) raw.data(), q.data(), kMatElems);
                    if (cudaMemcpy(dst + (size_t) pi * kMatQ8, q.data(), kMatQ8, cudaMemcpyHostToDevice) != cudaSuccess) {
                        cudaGetLastError();
                        err = "ling dspark: upload " + std::string(nm);
                        goto bad;
                    }
                }
                L.eg[e] = {dst, 8};
                L.eu[e] = {dst + kMatQ8, 8};
                L.ed[e] = {dst + 2 * kMatQ8, 8};
            }
        }
    }
    if (!ld_alloc_scratch(D, err)) goto bad;
    lingd_ = D;
    std::fprintf(stderr, "ling dspark: %s loaded (%.2f GB VRAM; dense BF16, 384 experts Q8_0; window %d, ring %d)\n",
                 dir.c_str(), (double) D->vram / 1073741824.0, kWindow, kRing);
    return true;
bad:
    // the caller's lambda already set err on the failing step; ensure cleanup
    {
        const std::string keep = err;
        lingd_ = D;
        lingd_destroy();
        err = keep.empty() ? "ling dspark: load failed" : keep;
    }
    return false;
}

bool Glm5Model::lingd_load_fq4(const std::string& dir, std::string& err) {
    if (!g_.ling || !g_.ling_csa || g_.n_embd != kH || g_.n_vocab != kV || g_.n_layers != 72) {
        err = "ling dspark fq4: only Ling-3.3-flash (hidden 4096, vocab 157184, 72 layers) is supported";
        return false;
    }
    if (lingd_ != nullptr) return true;
    bool ok = false;
    const std::string man = read_file_text(dir + "/fitq_manifest.json", ok);
    if (!ok) {
        err = "ling dspark fq4: cannot read " + dir + "/fitq_manifest.json";
        return false;
    }
    std::string ns;
    ns.reserve(man.size() + 1);
    for (char c : man)
        if (c != ' ' && c != '\n' && c != '\r' && c != '\t') ns += c;
    auto has = [&](const char* x) { return ns.find(x) != std::string::npos; };
    static const char* need[] = {
        "\"format\":\"FITQ\"", "\"version\":2", "\"tile_order\":\"input_major\"",
        "\"effort\":\"1x\"", "\"had_block_in\":128", "\"rht\":true", "LingV3ForCausalLMDSparkMLA",
        "\"block_size\":5", "\"mask_token_id\":156894", "\"target_layer_ids\":[55,63,71]",
        "\"num_hidden_layers\":3", "\"num_target_layers\":72", "\"num_experts\":128",
        "\"num_experts_per_tok\":4", "\"markov_rank\":256", "\"q_lora_rank\":1536", "\"kv_lora_rank\":512",
        "\"num_attention_heads\":64"};
    for (const char* x : need)
        if (!has(x)) {
            err = std::string("ling dspark fq4: manifest is not the expected Ling DSpark fq4 checkpoint (") + x + ")";
            return false;
        }
    const auto count_sub = [&](const char* sub) {
        size_t c = 0, at = 0;
        const size_t n = std::strlen(sub);
        while ((at = ns.find(sub, at)) != std::string::npos) {
            ++c;
            at += n;
        }
        return c;
    };
    int fcode = 0;
    std::string flabel;
    if (has("\"linear\":\"fq2p5\"") && count_sub("\"code\":\"fq2p5\"") >= 1179) {
        fcode = 7;
        flabel = "fq2p5";
    } else if (has("\"linear\":\"fq4\"") && count_sub("\"code\":\"fq4\"") >= 1179) {
        fcode = 10;
        flabel = "fq4";
    } else {
        err = "ling dspark fitq: manifest linear code is not uniform fq2p5 or fq4";
        return false;
    }
    float funit = 0.0f;
    {
        const size_t up = ns.find("\"unit\":");
        if (up == std::string::npos) {
            err = "ling dspark fitq: manifest has no unit";
            return false;
        }
        const size_t u0 = up + 7;
        size_t u1 = u0;
        while (u1 < ns.size() && ns[u1] != ',' && ns[u1] != '}') ++u1;
        const std::string ustr = ns.substr(u0, u1 - u0);
        funit = (float) std::strtod(ustr.c_str(), nullptr);
        if (!(funit > 0.0f) || !std::isfinite(funit) || count_sub(("\"unit\":" + ustr).c_str()) < 1179) {
            err = "ling dspark fitq: manifest unit entries are not uniform";
            return false;
        }
    }
    static const char* per_tensor[] = {"\"rot_in\":128", "\"rot_out\":1",
                                       "\"tile_order\":\"input_major\"", "\"sign_in\":\"DRAFT.in."};
    for (const char* x : per_tensor)
        if (count_sub(x) < 1179) {
            err = std::string("ling dspark fitq: manifest entries are not uniform in ") + x;
            return false;
        }
    const std::string path = dir + "/model.safetensors";
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) {
        err = "ling dspark fq4: cannot open " + path;
        return false;
    }
    uint8_t hlen[8];
    if (std::fread(hlen, 1, 8, f) != 8) {
        std::fclose(f);
        err = "ling dspark fq4: header read failed";
        return false;
    }
    uint64_t hl = 0;
    for (int i = 7; i >= 0; --i) hl = (hl << 8) | hlen[i];
    if (hl == 0 || hl > (64ull << 20)) {
        std::fclose(f);
        err = "ling dspark fq4: bad safetensors header size";
        return false;
    }
    std::string hdr((size_t) hl, '\0');
    if (std::fread(&hdr[0], 1, (size_t) hl, f) != (size_t) hl) {
        std::fclose(f);
        err = "ling dspark fq4: header read failed";
        return false;
    }
    if (fseeko(f, 0, SEEK_END) != 0) {
        std::fclose(f);
        err = "ling dspark fq4: file seek failed";
        return false;
    }
    const uint64_t file_size = (uint64_t) ftello(f);
    const uint64_t data_off = 8 + hl;
    if (file_size <= data_off + (1ull << 30)) {
        std::fclose(f);
        err = "ling dspark fq4: model.safetensors is too small";
        return false;
    }
    const uint64_t data_size = file_size - data_off;
    if (!has(("\"bytes\":" + std::to_string((unsigned long long) file_size)).c_str()) ||
        !has(("\"data_offset\":" + std::to_string((unsigned long long) data_off)).c_str())) {
        std::fclose(f);
        err = "ling dspark fq4: safetensors layout disagrees with fitq_manifest.json";
        return false;
    }
    struct TmpBuf {
        void* p = nullptr;
        ~TmpBuf() {
            if (p != nullptr) cudaFree(p);
        }
        bool alloc(size_t n) {
            if (cudaMalloc(&p, n) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            return true;
        }
    };
    auto* D = new LingDSparkState();
    D->fp = f;
    D->base = data_off;
    D->fq4 = true;
    D->prof = std::getenv("STRATA_LING_DSPARK_PROF") != nullptr;
    D->fq_store = std::make_unique<strata::kernels::fitq::DenseWeight[]>(1179);
    D->fq_cap = 1179;
    D->fq_n = 0;
    const auto fail = [&](const std::string& why) -> bool {
        err = why;
        return false;
    };
    const auto load_impl = [&]() -> bool {
        namespace fq = strata::kernels::fitq;
        void* arena = nullptr;
        if (!ld_dev_alloc(D, (size_t) data_size, &arena)) return fail("ling dspark fq4: out of VRAM for the weights");
        std::vector<uint8_t> iobuf((size_t) (16 << 20));
        for (uint64_t off = 0; off < data_size;) {
            const size_t chunk = (size_t) std::min<uint64_t>(iobuf.size(), data_size - off);
            if (fseeko(f, (off_t) (data_off + off), SEEK_SET) != 0 ||
                std::fread(iobuf.data(), 1, chunk, f) != chunk)
                return fail("ling dspark fq4: model.safetensors read failed");
            if (cudaMemcpy((uint8_t*) arena + off, iobuf.data(), chunk, cudaMemcpyHostToDevice) != cudaSuccess) {
                cudaGetLastError();
                return fail("ling dspark fq4: model.safetensors upload failed");
            }
            off += chunk;
        }
        const auto get_t = [&](const std::string& name, STen& t) -> bool {
            std::string e;
            if (!parse_sten(hdr, name, t, e)) return fail(e);
            if (t.end < t.off || t.off > data_size || t.end > data_size)
                return fail("ling dspark fq4: tensor out of range: " + name);
            return true;
        };
        const auto dev_ptr = [&](const std::string& name, const char* dtype, long long nelem,
                                 const uint8_t** out) -> bool {
            STen t;
            if (!get_t(name, t)) return false;
            if (t.dtype != dtype || shape_numel(t) != nelem)
                return fail("ling dspark fq4: tensor " + name + " has the wrong dtype or shape");
            *out = (const uint8_t*) arena + t.off;
            return true;
        };
        const auto exact_f32 = [&](const std::string& name, long long n, float** out) -> bool {
            STen t;
            if (!get_t(name, t)) return false;
            if (shape_numel(t) != n || (t.dtype != "BF16" && t.dtype != "F32"))
                return fail("ling dspark fq4: exact tensor " + name + " has the wrong dtype or shape");
            const size_t nb = (size_t) (t.end - t.off);
            std::vector<uint8_t> raw(nb);
            if (cudaMemcpy(raw.data(), (const uint8_t*) arena + t.off, nb, cudaMemcpyDeviceToHost) != cudaSuccess) {
                cudaGetLastError();
                return fail("ling dspark fq4: exact tensor copy failed: " + name);
            }
            std::vector<float> h((size_t) n);
            if (t.dtype == "BF16")
                ld_bf16_to_f32_host(raw.data(), h.data(), (size_t) n);
            else
                std::memcpy(h.data(), raw.data(), std::min(nb, h.size() * 4));
            float* p = nullptr;
            if (!ld_dev_alloc(D, h.size() * 4, (void**) &p)) return fail("ling dspark fq4: out of VRAM at " + name);
            if (cudaMemcpy(p, h.data(), h.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
                cudaGetLastError();
                return fail("ling dspark fq4: upload failed: " + name);
            }
            *out = p;
            return true;
        };
        const long long tile_words = fcode == 7 ? 20 : 32;
        const auto add_fq = [&](const std::string& name, int n, int k, fq::DenseWeight** out) -> bool {
            if (D->fq_n >= D->fq_cap) return fail("ling dspark fitq: too many FITQ matrices");
            const uint8_t *sw = nullptr, *ss = nullptr, *si = nullptr;
            if (!dev_ptr(name + ".streams", "U32", (long long) (k / 16) * (n / 16) * tile_words, &sw)) return false;
            if (!dev_ptr(name + ".s_row", "F32", n, &ss)) return false;
            if (name.size() <= 7 || name.substr(name.size() - 7) != ".weight")
                return fail("ling dspark fq4: unexpected weight name " + name);
            const std::string sname = "DRAFT.in." + name.substr(0, name.size() - 7) + ".signs";
            if (!dev_ptr(sname, "U32", (k + 31) / 32, &si)) return false;
            fq::DenseWeight& dw = D->fq_store[D->fq_n++];
            dw.w = sw;
            dw.s_row = (const float*) ss;
            dw.out_signs = nullptr;
            dw.sign_in = (const uint32_t*) si;
            dw.unit = funit;
            dw.code = fcode;
            dw.rot_in = 128;
            dw.rot_out = 1;
            dw.n = n;
            dw.k = k;
            *out = &dw;
            return true;
        };
        fq::DenseWeight* dw = nullptr;
        if (!add_fq("dspark.target_proj.weight", kH, kTapW, &dw)) return false;
        D->target_proj = {dw, fq::kTypeFITQ};
        if (!exact_f32("dspark.target_norm.weight", kH, &D->target_norm)) return false;
        if (!exact_f32("dspark.final_layernorm.weight", kH, &D->final_norm)) return false;
        if (!add_fq("dspark.markov_head.markov_w1.weight", kV, kRank, &dw)) return false;
        D->markov_w1_fq = dw;
        if (!add_fq("dspark.markov_head.markov_w2.weight", kV, kRank, &dw)) return false;
        D->markov_w2_fq = dw;
        if (!exact_f32("dspark.confidence_head.proj.weight", kH + kRank, &D->conf_w)) return false;
        {
            float* cb = nullptr;
            if (!exact_f32("dspark.confidence_head.proj.bias", 1, &cb)) return false;
            cudaMemcpy(&D->conf_bias_h, cb, sizeof(float), cudaMemcpyDeviceToHost);
        }
        {
            float inv[32];
            for (int i = 0; i < 32; ++i) inv[i] = (float) std::pow(20000000.0, -2.0 * (double) i / 64.0);
            if (!ld_dev_alloc(D, sizeof inv, (void**) &D->inv_freq)) return fail("ling dspark fq4: inv_freq");
            cudaMemcpy(D->inv_freq, inv, sizeof inv, cudaMemcpyHostToDevice);
        }
        for (int li = 0; li < kL; ++li) {
            LdLayer& L = D->L[li];
            const std::string lp = "dspark.layers." + std::to_string(li) + ".";
            if (!exact_f32(lp + "input_layernorm.weight", kH, &L.in_norm)) return false;
            if (!exact_f32(lp + "post_attention_layernorm.weight", kH, &L.post_norm)) return false;
            if (!add_fq(lp + "attention.q_a_proj.weight", kQLora, kH, &dw)) return false;
            L.q_a = {dw, fq::kTypeFITQ};
            if (!exact_f32(lp + "attention.q_a_layernorm.weight", kQLora, &L.q_a_norm)) return false;
            if (!add_fq(lp + "attention.q_b_proj.weight", kQDim, kQLora, &dw)) return false;
            L.q_b = {dw, fq::kTypeFITQ};
            if (!add_fq(lp + "attention.kv_a_proj_with_mqa.weight", kKvW, kH, &dw)) return false;
            L.kv_a = {dw, fq::kTypeFITQ};
            if (!exact_f32(lp + "attention.kv_a_layernorm.weight", kKvLora, &L.kv_a_norm)) return false;
            if (!add_fq(lp + "attention.kv_b_proj.weight", kHeads * (kQkNope + kVDim), kKvLora, &dw)) return false;
            L.kv_b_fq = dw;
            {
                const uint8_t* gp = nullptr;
                if (!dev_ptr(lp + "attention.g_proj.weight", "BF16", (long long) kHeads * kH, &gp)) return false;
                L.g_proj = {gp, gf::kTypeBF16};
            }
            if (!add_fq(lp + "attention.dense.weight", kH, kOutDim, &dw)) return false;
            L.o_proj = {dw, fq::kTypeFITQ};
            {
                const uint8_t* rp = nullptr;
                if (!dev_ptr(lp + "mlp.gate.weight", "BF16", (long long) kExperts * kH, &rp)) return false;
                L.router = {rp, gf::kTypeBF16};
            }
            {
                const uint8_t* eb = nullptr;
                if (!dev_ptr(lp + "mlp.gate.expert_bias", "F32", kExperts, &eb)) return false;
                L.expert_bias = (float*) eb;
                cudaMemcpy(L.bias_h, eb, sizeof L.bias_h, cudaMemcpyDeviceToHost);
            }
            if (!add_fq(lp + "mlp.shared_experts.gate_proj.weight", kShared, kH, &dw)) return false;
            L.sh_gate = {dw, fq::kTypeFITQ};
            if (!add_fq(lp + "mlp.shared_experts.up_proj.weight", kShared, kH, &dw)) return false;
            L.sh_up = {dw, fq::kTypeFITQ};
            if (!add_fq(lp + "mlp.shared_experts.down_proj.weight", kH, kShared, &dw)) return false;
            L.sh_down = {dw, fq::kTypeFITQ};
            for (int e = 0; e < kExperts; ++e) {
                const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
                if (!add_fq(ep + "gate_proj.weight", kInter, kH, &dw)) return false;
                L.eg[e] = {dw, fq::kTypeFITQ};
                if (!add_fq(ep + "up_proj.weight", kInter, kH, &dw)) return false;
                L.eu[e] = {dw, fq::kTypeFITQ};
                if (!add_fq(ep + "down_proj.weight", kH, kInter, &dw)) return false;
                L.ed[e] = {dw, fq::kTypeFITQ};
            }
        }
        if (D->fq_n != 1179) return fail("ling dspark fq4: expected 1179 packed matrices, got " + std::to_string(D->fq_n));
        if (!fq::prepare(256, kTapW, kV)) return fail("ling dspark fq4: the FITQ dense scratch did not allocate");
        {
            // kv_b_proj [16384, 512] -> per-head wk / wv BF16 via the identity input (the FITQ decoder itself).
            TmpBuf x512, y512;
            if (!x512.alloc((size_t) 512 * 512 * 4) || !y512.alloc((size_t) 512 * 16384 * 4))
                return fail("ling dspark fq4: out of VRAM for the kv_b decode");
            std::vector<float> hx((size_t) 512 * 512, 0.0f);
            for (int i = 0; i < 512; ++i) hx[(size_t) i * 512 + i] = 1.0f;
            if (cudaMemcpy(x512.p, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
                cudaGetLastError();
                return fail("ling dspark fq4: kv_b identity upload failed");
            }
            for (int li = 0; li < kL; ++li) {
                if (!fq::dense_run(*D->L[li].kv_b_fq, x512.p, 512, 512, (float*) y512.p, 16384, 1.0f, nullptr,
                                   fq::Input::F32, 0))
                    return fail("ling dspark fq4: kv_b decode failed");
                void *pw = nullptr, *pv = nullptr;
                if (!ld_dev_alloc(D, (size_t) kHeads * kQkNope * kKvLora * 2, &pw) ||
                    !ld_dev_alloc(D, (size_t) kHeads * kVDim * kKvLora * 2, &pv))
                    return fail("ling dspark fq4: out of VRAM for wk/wv");
                D->L[li].wk = pw;
                D->L[li].wv = pv;
                ld_kvb_split_k<<<512, 256, 0, 0>>>((const float*) y512.p, (uint16_t*) pw, (uint16_t*) pv);
                if (cudaGetLastError() != cudaSuccess)
                    return fail("ling dspark fq4: kv_b split kernel failed");
            }
            if (cudaStreamSynchronize(0) != cudaSuccess)
                return fail("ling dspark fq4: kv_b decode sync failed");
        }
        {
            TmpBuf x256;
            if (!x256.alloc((size_t) kRank * kRank * 4)) return fail("ling dspark fq4: out of VRAM for the W1 decode");
            std::vector<float> hx((size_t) kRank * kRank, 0.0f);
            for (int i = 0; i < kRank; ++i) hx[(size_t) i * kRank + i] = 1.0f;
            if (cudaMemcpy(x256.p, hx.data(), hx.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
                cudaGetLastError();
                return fail("ling dspark fq4: W1 identity upload failed");
            }
            if (!ld_dev_alloc(D, (size_t) kRank * kV * 4, (void**) &D->W1_T))
                return fail("ling dspark fq4: out of VRAM for the decoded markov_w1");
            if (!fq::dense_run(*D->markov_w1_fq, x256.p, kRank, kRank, D->W1_T, kV, 1.0f, nullptr, fq::Input::F32, 0))
                return fail("ling dspark fq4: markov_w1 decode failed");
            if (cudaStreamSynchronize(0) != cudaSuccess) return fail("ling dspark fq4: markov_w1 decode sync failed");
            if (!ld_dev_alloc(D, (size_t) kRank * 4, (void**) &D->mvec) ||
                !ld_dev_alloc(D, (size_t) kV * 4, (void**) &D->mkv_scores))
                return fail("ling dspark fq4: out of VRAM for the markov scratch");
        }
        if (!ld_alloc_scratch(D, err)) return false;
        return true;
    };
    if (!load_impl()) {
        const std::string keep = err;
        lingd_ = D;
        lingd_destroy();
        err = keep.empty() ? "ling dspark fq4: load failed" : keep;
        return false;
    }
    lingd_ = D;
    std::fprintf(stderr, "ling dspark: %s loaded (%.2f GB VRAM; FITQ2 %s dense + experts, 1179 matrices; window %d, ring %d)\n",
                 dir.c_str(), (double) D->vram / 1073741824.0, flabel.c_str(), kWindow, kRing);
    return true;
}

void Glm5Model::lingd_destroy() {
    auto* D = (LingDSparkState*) lingd_;
    if (D == nullptr) return;
    lingd_ = nullptr;
    if (D->fp != nullptr) std::fclose(D->fp);
    for (void* p : D->allocs)
        if (p != nullptr) cudaFree(p);
    delete D;
}

size_t Glm5Model::lingd_vram_bytes() const {
    const auto* D = (const LingDSparkState*) lingd_;
    return D != nullptr ? D->vram : 0;
}

void Glm5Model::lingd_reset() {
    auto* D = (LingDSparkState*) lingd_;
    if (D == nullptr) return;
    D->ctx_lo = D->ctx_end = pos_;
    D->win_p0 = -1;
}

void Glm5Model::lingd_report() const {
    const auto* D = (const LingDSparkState*) lingd_;
    if (D == nullptr || D->drafts == 0) return;
    std::fprintf(stderr, "ling dspark: %llu drafts, %.2f ms each, %.2f GB VRAM, %llu context commits\n",
                 (unsigned long long) D->drafts, D->ms_draft / (double) D->drafts,
                 (double) D->vram / 1073741824.0, (unsigned long long) D->commits);
}

void Glm5Model::lingd_tap_token(int il, const float* x, cudaStream_t s) {
    auto* D = (LingDSparkState*) lingd_;
    if (D == nullptr || x == nullptr) return;
    const int slot = tap_slot(il);
    if (slot < 0) return;
    ld_tap_copy_k<<<1, 256, 0, s>>>(x, kH, D->tok_taps, 1, kH, slot * kH);
}

void Glm5Model::lingd_tap_window(int il, const float* R, size_t stride, int T, cudaStream_t s) {
    auto* D = (LingDSparkState*) lingd_;
    if (D == nullptr || R == nullptr || T <= 0) return;
    const int slot = tap_slot(il);
    if (slot < 0) return;
    const int n = std::min(T, 8);
    ld_tap_copy_k<<<n, 256, 0, s>>>(R, (int64_t) stride, D->win_taps, n, kH, slot * kH);
}

void Glm5Model::lingd_tap_prompt(int il, const float* R, size_t stride, int T, int64_t p0, cudaStream_t s) {
    (void) p0;
    auto* D = (LingDSparkState*) lingd_;
    if (D == nullptr || R == nullptr || T <= 0) return;
    const int slot = tap_slot(il);
    if (slot < 0) return;
    const int ncap = std::min(T, kWindow);
    const float* src = R + (size_t) (T - ncap) * stride;
    ld_tap_copy_k<<<ncap, 256, 0, s>>>(src, (int64_t) stride, D->prompt_taps, ncap, kH, slot * kH);
}

static bool ld_commit_rows(Glm5Model* m, LingDSparkState* D, int64_t p0, int n, const uint16_t* taps, cudaStream_t s);

bool Glm5Model::lingd_prompt_commit(int64_t p0, int n, int T, const float* R, const float* ffn, cudaStream_t s,
                                    std::string& err) {
    auto* D = (LingDSparkState*) lingd_;
    if (D == nullptr || n <= 0) return true;
    const int nrows = std::min(n, kWindow);
    const float* rs = R + (size_t) (T - nrows) * (size_t) (4 * kH);
    const float* fs = ffn + (size_t) (T - nrows) * (size_t) kH;
    ld_tap_sum_k<<<nrows, 256, 0, s>>>(rs, (int64_t) (4 * kH), fs, (int64_t) kH, D->prompt_taps, nrows, kH, 2 * kH);
    if (!ld_commit_rows(this, D, p0, nrows, D->prompt_taps, s)) {
        err = "ling dspark: the prompt's context commit failed";
        return false;
    }
    return true;
}

static bool ld_commit_rows(Glm5Model* m, LingDSparkState* D, int64_t p0, int n, const uint16_t* taps, cudaStream_t s) {
    (void) m;
    if (n <= 0) return true;
    if (n > kWindow) {
        taps += (size_t) (n - kWindow) * kTapW;
        p0 += n - kWindow;
        n = kWindow;
    }
    for (int off = 0; off < n; off += kAbsorb) {
        const int rows = std::min(kAbsorb, n - off);
        const int64_t total = (int64_t) rows * kTapW;
        ld_bf16_to_f32_k<<<(unsigned) std::min<long long>(256, (total + 255) / 256), 256, 0, s>>>(
            taps + (size_t) off * kTapW, D->tap_f32, total);
        gf::MvJob j = {D->target_proj.w, nullptr, D->tap_f32, D->fcx, nullptr, 1.0f, D->target_proj.type, kTapW, kH};
        if (!gf::mvn(&j, 1, rows, s)) return false;
        ld_rmsnorm_k<<<rows, 256, 0, s>>>(D->fcx, D->target_norm, D->hctx, rows, kH, kEps);
        for (int li = 0; li < kL; ++li) {
            gf::MvJob jk = {D->L[li].kv_a.w, nullptr, D->hctx, D->kv_raw, nullptr, 1.0f, D->L[li].kv_a.type, kH, kKvW};
            if (!gf::mvn(&jk, 1, rows, s)) return false;
            ld_kv_ring_k<<<rows, 256, 0, s>>>(D->kv_raw, D->L[li].kv_a_norm, D->inv_freq, rows, p0 + off,
                                              D->ring[li], kRing);
        }
    }
    if (D->ctx_end != p0) D->ctx_lo = p0;
    D->ctx_end = p0 + n;
    if (D->ctx_lo < D->ctx_end - (kRing - kB)) D->ctx_lo = D->ctx_end - (kRing - kB);
    ++D->commits;
    return cudaGetLastError() == cudaSuccess;
}

bool Glm5Model::lingd_commit(int64_t p0, int n, bool prompt, cudaStream_t s) {
    auto* D = (LingDSparkState*) lingd_;
    if (D == nullptr || n <= 0) return true;
    return ld_commit_rows(this, D, p0, n, prompt ? D->prompt_taps : D->tok_taps, s);
}

void Glm5Model::lingd_window(int64_t p0, int T) {
    auto* D = (LingDSparkState*) lingd_;
    if (D == nullptr) return;
    D->win_p0 = p0;
    D->win_T = T;
}

void Glm5Model::lingd_settle() {
    auto* D = (LingDSparkState*) lingd_;
    if (D == nullptr || D->win_p0 < 0) return;
    const int64_t p0 = D->win_p0;
    const int n = (int) std::max<int64_t>(0, std::min<int64_t>(D->win_T, pos_ - p0));
    D->win_p0 = -1;
    if (n > 0) ld_commit_rows(this, D, p0, n, D->win_taps, fast_->cs);
}

bool Glm5Model::lingd_draft(int32_t y, int32_t* drafts, float* conf, std::string& err) {
    auto* D = (LingDSparkState*) lingd_;
    if (D == nullptr) { err = "ling dspark: not loaded"; return false; }
    FastState* F = fast_;
    cudaStream_t s = F->cs;
    const auto t0 = std::chrono::steady_clock::now();
    lingd_settle();
    const int64_t anchor = pos_;
    // target embedding rows
    {
        const strata::qt::Traits* tt = strata::qt::traits((strata::qt::Type) pack_emb_type_);
        if (tt == nullptr || tt->to_float == nullptr || pack_emb_src_ == nullptr) {
            err = "ling dspark: no target embedding dequantizer";
            return false;
        }
        const size_t rb = strata::qt::row_size((strata::qt::Type) pack_emb_type_, kH);
        std::vector<float> h((size_t) kB * kH);
        const int32_t ids[kB] = {y, kMask, kMask, kMask, kMask};
        for (int r = 0; r < kB; ++r)
            tt->to_float(pack_emb_src_ + (size_t) ids[r] * rb, h.data() + (size_t) r * kH, kH);
        cudaMemcpy(D->x, h.data(), h.size() * sizeof(float), cudaMemcpyHostToDevice);
    }
    const int32_t yv = y;
    cudaMemcpy(D->seq_dev, &yv, sizeof(int32_t), cudaMemcpyHostToDevice);
    int64_t lo = std::max<int64_t>(D->ctx_lo, anchor + 1 - kWindow);
    if (D->ctx_end != anchor || lo < 0) lo = anchor;
    if (lo > anchor) lo = anchor;
    const int hi = (int) (anchor + kB);
    const float scale = 1.0f / std::sqrt((float) (kQkNope + kQkRope));
    static const bool prof = std::getenv("STRATA_LING_DSPARK_PROF") != nullptr;

    for (int li = 0; li < kL; ++li) {
        const LdLayer& L = D->L[li];
        ld_rmsnorm_k<<<kB, 256, 0, s>>>(D->x, L.in_norm, D->normed, kB, kH, kEps);
        gf::MvJob j[3] = {
            {L.q_a.w, nullptr, D->normed, D->qa_in, nullptr, 1.0f, L.q_a.type, kH, kQLora},
            {L.kv_a.w, nullptr, D->normed, D->kv, nullptr, 1.0f, L.kv_a.type, kH, kKvW},
            {L.g_proj.w, nullptr, D->normed, D->g_buf, nullptr, 1.0f, L.g_proj.type, kH, kHeads},
        };
        if (!gf::mvn(j, 3, kB, s)) { err = "ling dspark: q_a/kv_a/g"; return false; }
        ld_rmsnorm_k<<<kB, 256, 0, s>>>(D->qa_in, L.q_a_norm, D->qr, kB, kQLora, kEps);
        gf::MvJob jb = {L.q_b.w, nullptr, D->qr, D->q_buf, nullptr, 1.0f, L.q_b.type, kQLora, kQDim};
        if (!gf::mvn(&jb, 1, kB, s)) { err = "ling dspark: q_b"; return false; }
        ld_kv_ring_k<<<kB, 256, 0, s>>>(D->kv, L.kv_a_norm, D->inv_freq, kB, anchor, D->ring[li], kRing);
        ld_absorb_k<<<kHeads, 512, 0, s>>>(D->q_buf, (const uint16_t*) L.wk, D->qa, kB, kHeads);
        ld_rope_k<<<dim3(kB, kHeads), 32, 0, s>>>(D->q_buf + kQkNope, kHeads * kQHead, kQHead, D->qa + kKvLora,
                                                   kHeads * kKvW, kKvW, kB, kHeads, D->inv_freq, (int) anchor);
        ld_mla_attn_k<<<dim3(kHeads, kSplit, kB), 256, 0, s>>>(D->qa, D->ring[li], D->po, D->pm, D->pl, kB, kHeads,
                                                               (int) lo, hi, kRing, kSplit, scale);
        ld_mla_merge_k<<<dim3(kHeads, kB), 256, 0, s>>>(D->po, D->pm, D->pl, D->ol, kB, kHeads, kSplit);
        ld_expand_k<<<kHeads, 256, 0, s>>>(D->ol, (const uint16_t*) L.wv, D->vn, kB, kHeads);
        ld_gate_k<<<dim3(kB, kHeads), kVDim, 0, s>>>(D->vn, D->g_buf, kB, kHeads, kVDim);
        gf::MvJob jo = {L.o_proj.w, nullptr, D->vn, D->o_buf, nullptr, 1.0f, L.o_proj.type, kOutDim, kH};
        if (!gf::mvn(&jo, 1, kB, s)) { err = "ling dspark: attention dense"; return false; }
        ld_add_rows_k<<<(unsigned) ((kB * kH + 255) / 256), 256, 0, s>>>(D->x, D->o_buf, (int64_t) kB * kH);
        ld_rmsnorm_k<<<kB, 256, 0, s>>>(D->x, L.post_norm, D->normed, kB, kH, kEps);
        gf::MvJob jr = {L.router.w, nullptr, D->normed, D->mlog, nullptr, 1.0f, L.router.type, kH, kExperts};
        if (!gf::mvn(&jr, 1, kB, s)) { err = "ling dspark: router"; return false; }
        if (cudaStreamSynchronize(s) != cudaSuccess) { err = "ling dspark: router sync"; return false; }
        float mlog_h[kB * kExperts];
        cudaMemcpy(mlog_h, D->mlog, sizeof mlog_h, cudaMemcpyDeviceToHost);
        int picks[kB][kTopK];
        float wts[kB][kTopK];
        for (int r = 0; r < kB; ++r) ld_route_row(mlog_h + r * kExperts, L.bias_h, picks[r], wts[r]);
        if (!D->fq4) gf::quantize_q8_1(D->normed, D->normed_q8, kB * kH, s);
        // shared expert
        gf::MvJob js[2] = {
            {L.sh_gate.w, nullptr, D->normed, D->gate_tmp, nullptr, 1.0f, L.sh_gate.type, kH, kShared},
            {L.sh_up.w, nullptr, D->normed, D->up_tmp, nullptr, 1.0f, L.sh_up.type, kH, kShared},
        };
        if (!gf::mvn(js, 2, kB, s)) { err = "ling dspark: shared gate/up"; return false; }
        ld_swiglu_k<<<(unsigned) ((kB * kShared + 255) / 256), 256, 0, s>>>(D->gate_tmp, D->up_tmp, D->act_tmp,
                                                                           kB * kShared);
        gf::MvJob jsd = {L.sh_down.w, nullptr, D->act_tmp, D->moe_out, nullptr, 1.0f, L.sh_down.type, kShared, kH};
        if (!gf::mvn(&jsd, 1, kB, s)) { err = "ling dspark: shared down"; return false; }
        // routed experts
        const size_t q8e = (size_t) (kH / 32) * 36;
        for (int r = 0; r < kB; ++r) {
            const uint8_t* xq = D->fq4 ? nullptr : D->normed_q8 + (size_t) r * q8e;
            for (int k = 0; k < kTopK; ++k) {
                const int e = picks[r][k];
                const float w = wts[r][k];
                if (e < 0) continue;
                const float* xr = D->normed + (size_t) r * kH;
                gf::MvJob je[2] = {
                    {L.eg[e].w, xq, xr, D->gate_tmp, nullptr, 1.0f, L.eg[e].type, kH, kInter},
                    {L.eu[e].w, xq, xr, D->up_tmp, nullptr, 1.0f, L.eu[e].type, kH, kInter},
                };
                if (!gf::mv(je, 2, s)) { err = "ling dspark: routed gate/up"; return false; }
                ld_swiglu_k<<<(unsigned) ((kInter + 255) / 256), 256, 0, s>>>(D->gate_tmp, D->up_tmp, D->act_tmp, kInter);
                if (!D->fq4) gf::quantize_q8_1(D->act_tmp, D->act_q8, kInter, s);
                gf::MvJob jd = {L.ed[e].w, D->act_q8, D->act_tmp, D->down_tmp, nullptr, 1.0f, L.ed[e].type, kInter, kH};
                if (!gf::mv(&jd, 1, s)) { err = "ling dspark: routed down"; return false; }
                ld_axpy_k<<<(unsigned) ((kH + 255) / 256), 256, 0, s>>>(D->moe_out + (size_t) r * kH, D->down_tmp, w,
                                                                      kH);
            }
        }
        ld_add_rows_k<<<(unsigned) ((kB * kH + 255) / 256), 256, 0, s>>>(D->x, D->moe_out, (int64_t) kB * kH);
    }
    // final norm, shared target head
    ld_rmsnorm_k<<<kB, 256, 0, s>>>(D->x, D->final_norm, D->xf, kB, kH, kEps);
    {
        const WSlot& ow = ws_map_.at("output.weight");
        gf::MvJob jh = {ow.q, nullptr, D->xf, D->logits, nullptr, 1.0f, ow.type, kH, kV};
        if (ow.type == 0) jh.w = ow.f32;
        if (!gf::mvn(&jh, 1, kB, s)) { err = "ling dspark: target output head"; return false; }
    }
    // Markov chain: 5 sequential top-1 steps over the shared rank-256 head
    if (D->fq4) {
        for (int step = 0; step < kB; ++step) {
            ld_gather_k<<<1, 256, 0, s>>>(D->W1_T, D->seq_dev, step, D->mvec, kRank, kV);
            gf::MvJob jm = {D->markov_w2_fq, nullptr, D->mvec, D->mkv_scores, nullptr, 1.0f,
                            strata::kernels::fitq::kTypeFITQ, kRank, kV};
            if (!gf::mv(&jm, 1, s)) { err = "ling dspark: FITQ markov w2"; return false; }
            ld_argmax_add_k<<<1, 256, 0, s>>>(D->mkv_scores, D->logits + (size_t) step * kV, D->seq_dev + step + 1, kV);
        }
        ld_conf_fq_k<<<kB, 256, 0, s>>>(D->xf, D->W1_T, D->seq_dev, D->conf_w, D->conf_bias_h, D->conf_dev,
                                        kH, kRank, kV, kB);
    } else {
        for (int step = 0; step < kB; ++step) {
            ld_markov_top1_k<<<D->n_vocab_blks, 256, 0, s>>>((const float*) D->logits, (const uint16_t*) D->markov_w1,
                                                             (const uint16_t*) D->markov_w2, D->seq_dev, D->blk_pairs, kV,
                                                             step);
            ld_pick_merge_k<<<1, 256, 0, s>>>(D->blk_pairs, D->n_vocab_blks, nullptr, D->seq_dev, step);
        }
        ld_conf_k<<<kB, 256, 0, s>>>(D->xf, (const uint16_t*) D->markov_w1, D->seq_dev, D->conf_w, D->conf_bias_h,
                                     D->conf_dev, kH, kRank, 1, kB);
    }
    int h_seq[kB + 1];
    float h_conf[kB];
    cudaMemcpyAsync(h_seq, D->seq_dev, sizeof h_seq, cudaMemcpyDeviceToHost, s);
    cudaMemcpyAsync(h_conf, D->conf_dev, sizeof h_conf, cudaMemcpyDeviceToHost, s);
    if (cudaStreamSynchronize(s) != cudaSuccess) {
        err = std::string("ling dspark: draft sync: ") + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    for (int i = 0; i < kB; ++i) {
        const int tok = h_seq[i + 1];
        drafts[i] = (tok >= 0 && tok < kV) ? tok : -1;
        conf[i] = h_conf[i];
        if (drafts[i] < 0) {
            for (int j = i; j < kB; ++j) {
                drafts[j] = -1;
                conf[j] = 0.0f;
            }
            break;
        }
    }
    ++D->drafts;
    D->ms_draft += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (prof && (D->drafts <= 4 || D->drafts % 16 == 1))
        std::fprintf(stderr, "ling dspark: draft %llu %.2f ms conf %.2f %.2f %.2f %.2f %.2f toks %d %d %d %d %d\n",
                     (unsigned long long) D->drafts, D->ms_draft / (double) D->drafts, conf[0], conf[1], conf[2],
                     conf[3], conf[4], drafts[0], drafts[1], drafts[2], drafts[3], drafts[4]);
    return true;
}

}  // namespace strata::core
