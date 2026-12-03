// QVB8 multi-row GEMM for sm_70 (V100) on fp16 tensor cores: Y[M, Q] = X[M, P] . W^T, 2 <= M <= 16.
//
// Why: the GEMV kernels (qvb8_gemv_multi_v3, qvb8_gemv_rb) cost ~12 ms more per extra row on the V100 pair
// (27B half per card: 21 ms at M=1, 75 ms at M=8); the tensor-core path (mma_multi) is sm_80+. Here each weight is
// decoded ONCE per launch into shared memory as fp16 and all M rows are multiplied with wmma 16x16x16.
//
// Weight value: fp16(min_s + id * tau_s) -- the certified fp16 restore that the M>8 decode path and the sm_80
// mma path multiply. Escapes (weights stored verbatim) are corrected afterwards, as the GEMV path does.
// Layout: a block owns NT=64 output rows and a K range (split-K over gridDim.y); it walks K in 64-wide chunks:
// decode W[64 rows, 64 cols] -> smem (any bit width 1..16, read straight from each row's bit offset), X[16, 64] ->
// smem (rows >= M zero), then 4 warps each do 4 wmma k-steps on their 16 output rows. Partials are summed in a fixed
// order (deterministic).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_fp16.h>
#include <mma.h>

using namespace nvcuda;

constexpr int NT = 64;          // output rows per block
#ifndef QVB8_WMMA_KT
#define QVB8_WMMA_KT 128   // 2026-11-21 V100: 6 linears of a 27B layer, M=8: 1.687 -> 1.554 ms (each row reads 128 B per chunk)
#endif
constexpr int KT = QVB8_WMMA_KT; // K chunk
constexpr int LD = KT + 8;      // smem leading dimension (halves), multiple of 8, breaks bank conflicts
constexpr int THREADS = 128;    // 4 warps

__device__ __forceinline__ uint32_t qv_field(const uint32_t* __restrict__ w32, int64_t bit, int nb) {
    const int64_t w = bit >> 5;
    const uint32_t lo = __ldg(w32 + w), hi = __ldg(w32 + w + 1);
    return __funnelshift_r(lo, hi, (uint32_t)(bit & 31)) & ((1u << nb) - 1u);
}

// FACT (algebraic factoring): w = mu + tau*id, so y = mu * sum(x) + tau * sum(id * x). Rows of <= 11 bits feed the
// raw id to the tensor cores (an integer < 2048 is exact in fp16: the weight is not rounded at all) and the block adds
// mu * sum(x) + tau * acc in fp32 at the end; wider rows keep the value form fp16(mu + tau*id).
__device__ __forceinline__ bool qv_fact_row(int nb) { return nb > 0 && nb <= 11; }

template <bool FACT>
__global__ void __launch_bounds__(THREADS) qvb8_wmma_kernel(
    const half* __restrict__ X,            // (M, P) fp16
    const uint8_t* __restrict__ ids,       // packed bits, 4-byte aligned, >= 8 bytes of tail pad
    const float* __restrict__ min_s,
    const uint8_t* __restrict__ nbits,
    const int64_t* __restrict__ bit_off,
    const float* __restrict__ tau_s,
    float* __restrict__ Y,                 // (S, M, Q) partials
    int P, int Q, int M, int k_per) {
    __shared__ __align__(32) half Ws[NT * LD];   // [n][k]: W rows, read as B = W^T in col-major
    __shared__ __align__(32) half Xs[16 * LD];   // [m][k]
    __shared__ int64_t s_off[NT];
    __shared__ int s_nb[NT];
    __shared__ float s_min[NT], s_tau[NT];
    __shared__ float s_sx[16];                   // sum of this block's K range of each X row (FACT)

    const int tid = threadIdx.x, warp = tid / 32;
    const int n0 = blockIdx.x * NT;
    const int k_begin = blockIdx.y * k_per;
    const int k_end = min(P, k_begin + k_per);
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(ids);

    if (tid < NT) {
        const int q = n0 + tid;
        const bool ok = q < Q;
        s_off[tid] = ok ? bit_off[q] : 0;
        s_nb[tid] = ok ? (int)nbits[q] : 0;
        s_min[tid] = ok ? min_s[q] : 0.f;
        s_tau[tid] = ok ? tau_s[q] : 0.f;
    }
    if (tid < 16) s_sx[tid] = 0.f;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    __syncthreads();

    // Software pipeline: the 3 words of every 8-weight group of the NEXT chunk are loaded into registers while the
    // tensor cores work on this chunk, so the DRAM latency overlaps the math.
    constexpr int G = NT * (KT / 8) / THREADS;
    uint32_t wa[G], wb[G], wc[G];
    auto prefetch = [&](int k0) {
        #pragma unroll
        for (int u = 0; u < G; ++u) {
            const int gi = tid + u * THREADS;
            const int r = gi / (KT / 8), k = k0 + (gi % (KT / 8)) * 8;
            const int nb = s_nb[r];
            if (nb > 0 && nb <= 8 && k + 8 <= k_end) {
                const int64_t w = (s_off[r] + (int64_t)k * nb) >> 5;
                wa[u] = __ldg(w32 + w); wb[u] = __ldg(w32 + w + 1); wc[u] = __ldg(w32 + w + 2);
            }
        }
    };
    if (k_begin < k_end) prefetch(k_begin);
    for (int k0 = k_begin; k0 < k_end; k0 += KT) {
        #pragma unroll
        for (int u = 0; u < G; ++u) {
            const int gi = tid + u * THREADS;
            const int r = gi / (KT / 8), g = gi % (KT / 8), k = k0 + g * 8;
            const int nb = s_nb[r];
            __align__(16) half out[8];
            if (nb > 0 && nb <= 8 && k + 8 <= k_end) {
                const uint32_t sh = (uint32_t)((s_off[r] + (int64_t)k * nb) & 31);
                const uint64_t win = (uint64_t)__funnelshift_r(wa[u], wb[u], sh)
                                   | ((uint64_t)__funnelshift_r(wb[u], wc[u], sh) << 32);
                const uint32_t mask = (1u << nb) - 1u;
                const float m = s_min[r], ts = s_tau[r];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const uint32_t id = (uint32_t)(win >> (j * nb)) & mask;
                    const float idf = __uint_as_float(id | 0x4B000000u) - 8388608.0f;
                    out[j] = __float2half_rn(FACT ? idf : fmaf(idf, ts, m));
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float v = 0.f;
                    if (nb > 0 && k + j < k_end) {
                        const uint32_t id = qv_field(w32, s_off[r] + (int64_t)(k + j) * nb, nb);
                        const float idf = __uint_as_float(id | 0x4B000000u) - 8388608.0f;
                        v = (FACT && qv_fact_row(nb)) ? idf : fmaf(idf, s_tau[r], s_min[r]);
                    }
                    out[j] = __float2half_rn(v);
                }
            }
            *reinterpret_cast<uint4*>(Ws + r * LD + g * 8) = *reinterpret_cast<const uint4*>(out);
        }
        for (int e = tid; e < 16 * KT; e += THREADS) {
            const int m = e / KT, c = e % KT, k = k0 + c;
            Xs[m * LD + c] = (m < M && k < k_end) ? X[(int64_t)m * P + k] : __float2half(0.f);
        }
        __syncthreads();
        if (FACT && tid < 16) {                  // fixed order: one thread per X row, sequential over the chunk
            float a = s_sx[tid];
            for (int c = 0; c < KT; ++c) a += __half2float(Xs[tid * LD + c]);
            s_sx[tid] = a;
        }
        if (k0 + KT < k_end) prefetch(k0 + KT);
        #pragma unroll
        for (int kk = 0; kk < KT; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
            wmma::load_matrix_sync(a, Xs + kk, LD);
            wmma::load_matrix_sync(b, Ws + warp * 16 * LD + kk, LD);
            wmma::mma_sync(acc, a, b, acc);
        }
        __syncthreads();
    }
    float* Cw = reinterpret_cast<float*>(Ws) + warp * 256;   // the weight tile is free now: reuse it (4 x 1 KB <= Ws)
    wmma::store_matrix_sync(Cw, acc, 16, wmma::mem_row_major);
    __syncwarp();
    float* Yp = Y + (int64_t)blockIdx.y * M * Q;
    const int lane = tid % 32;
    for (int e = lane; e < 16 * 16; e += 32) {
        const int m = e / 16, n = e % 16;
        const int q = n0 + warp * 16 + n;
        if (m < M && q < Q) {
            const int r = warp * 16 + n;
            float v = Cw[e];
            if (FACT && qv_fact_row(s_nb[r])) v = fmaf(s_tau[r], v, s_min[r] * s_sx[m]);
            Yp[(int64_t)m * Q + q] = v;
        }
    }
}

__global__ void qvb8_wmma_combine(const float* __restrict__ part, float* __restrict__ out, int64_t n, int S) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = part[i];
    for (int s = 1; s < S; ++s) a += part[(int64_t)s * n + i];
    out[i] = a;
}

// Escapes: add (exact - fp16(banded)) * X[m, c] per escaped element; esc_idx sorted by q, one thread per (m, run).
__global__ void qvb8_wmma_fix_escapes(
    const half* __restrict__ X, const uint8_t* __restrict__ ids, const float* __restrict__ min_s,
    const uint8_t* __restrict__ nbits, const int64_t* __restrict__ bit_off, const float* __restrict__ tau_s,
    const int64_t* __restrict__ esc_idx, const float* __restrict__ esc_vals, float* __restrict__ Y,
    int P, int Q, int M, int64_t n_esc, bool fact) {
    const int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const int m = blockIdx.y;
    if (i >= n_esc || m >= M) return;
    const int64_t q = esc_idx[i] / P;
    if (i > 0 && esc_idx[i - 1] / P == q) return;
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(ids);
    float a = 0.f;
    for (int64_t e = i; e < n_esc && esc_idx[e] / P == q; ++e) {
        const int c = (int)(esc_idx[e] - q * P);
        const int nb = nbits[q];
        const uint32_t id = qv_field(w32, bit_off[q] + (int64_t)c * nb, nb);
        const float bv = fmaf((float)id, tau_s[q], min_s[q]);
        const float banded = (fact && qv_fact_row(nb)) ? bv : __half2float(__float2half_rn(bv));
        a += __half2float(X[(int64_t)m * P + c]) * (esc_vals[e] - banded);
    }
    Y[(int64_t)m * Q + q] += a;
}

torch::Tensor qvb8_wmma(torch::Tensor X, torch::Tensor ids, torch::Tensor min_s, torch::Tensor nbits,
                        torch::Tensor bit_off, torch::Tensor tau_s, torch::Tensor esc_idx, torch::Tensor esc_vals,
                        int64_t P, int64_t split, bool factor) {
    const c10::cuda::OptionalCUDAGuard guard(device_of(X));
    TORCH_CHECK(X.dim() == 2 && X.size(1) == P, "qvb8_wmma: X must be (M, P)");
    const int64_t M = X.size(0), Q = min_s.numel();
    TORCH_CHECK(M >= 1 && M <= 16, "qvb8_wmma: M=", M, " outside 1..16");
    TORCH_CHECK((reinterpret_cast<uintptr_t>(ids.data_ptr<uint8_t>()) & 3u) == 0, "qvb8_wmma: ids must be 4-byte aligned");
    auto Xh = X.to(torch::kHalf).contiguous();
    auto stream = at::cuda::getCurrentCUDAStream();
    const int nblk = (int)((Q + NT - 1) / NT);
    int S = (int)std::max<int64_t>(1, split);
    int64_t k_per = ((P + S - 1) / S + KT - 1) / KT * KT;
    S = (int)((P + k_per - 1) / k_per);
    auto opts = torch::dtype(torch::kFloat).device(X.device());
    auto Y = torch::empty({M, Q}, opts);
    torch::Tensor part = S > 1 ? torch::empty({(int64_t)S * M, Q}, opts) : Y;
    auto kern = factor ? qvb8_wmma_kernel<true> : qvb8_wmma_kernel<false>;
    kern<<<dim3(nblk, S), THREADS, 0, stream>>>(
        (const half*)Xh.data_ptr<at::Half>(), ids.data_ptr<uint8_t>(), min_s.data_ptr<float>(),
        nbits.data_ptr<uint8_t>(), bit_off.data_ptr<int64_t>(), tau_s.data_ptr<float>(), part.data_ptr<float>(),
        (int)P, (int)Q, (int)M, (int)k_per);
    if (S > 1) {
        const int64_t n = M * Q;
        qvb8_wmma_combine<<<(int)((n + 255) / 256), 256, 0, stream>>>(part.data_ptr<float>(), Y.data_ptr<float>(), n, S);
    }
    const int64_t n_esc = esc_idx.numel();
    if (n_esc > 0) {
        qvb8_wmma_fix_escapes<<<dim3((int)((n_esc + 255) / 256), (int)M), 256, 0, stream>>>(
            (const half*)Xh.data_ptr<at::Half>(), ids.data_ptr<uint8_t>(), min_s.data_ptr<float>(),
            nbits.data_ptr<uint8_t>(), bit_off.data_ptr<int64_t>(), tau_s.data_ptr<float>(),
            esc_idx.data_ptr<int64_t>(), esc_vals.data_ptr<float>(), Y.data_ptr<float>(), (int)P, (int)Q, (int)M, n_esc,
            factor);
    }
    return Y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("qvb8_wmma", &qvb8_wmma, "QVB8 multi-row GEMM on sm_70 tensor cores (M <= 16)");
}
