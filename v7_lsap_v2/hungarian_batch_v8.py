"""
GPU 批次 Hungarian v8 = v7 的最短增廣路徑 + 由資料的低秩結構估出的初始對偶變數 v (暖啟動)。答案和 v7 一樣是最佳解 (在 float32 的捨入誤差內)。

原理：方陣的每一行最後都會配到，所以最短增廣路徑法從任何 v 出發都會得到最佳解；v 越準，搜尋越短。
這只在計算沒有捨入時嚴格成立：v 比成本大很多時，float32 會捨掉小數而得到較差的配對，所以估出的 v 太大時改從 0 開始 (LIMIT)。
真實的 P (Tangaroa) 接近低秩：很多列 (位置) 和行 (候選) 彼此相似，可以先合併成 256 x 256 的小矩陣估 v：
  1. embed  : 只讀 128 個抽樣行 / 列 (數值先開四次方根)，用隨機投影 + 一次冪疊代得到每列、每行的 8 維座標，再用 k-d 樹分成 256 組
  2. aggr   : 同組的列平均、同組的行平均，得到 256 x 256 的小矩陣
  3. sink   : 小矩陣上做 epsilon 由大到小、超鬆弛的 log Sinkhorn (矩陣放在暫存器，不讀顯存)
  4. expand : 對每一行做一次軟最小值，得到每一行的 v
  5. row1   : 在完整矩陣上再修正一次 (每列讀一遍)，同時算各列的最小成本給保護用
  6. sap7   : v7 的精確搜尋，從這個 v 出發

    from hungarian_batch_v8 import solve
    assign = solve(-P)                       # (B, n, n) float32 -> (B, n) cupy int32
    assign = solve(-P, bits=16)              # 搜尋時讀 16-bit 成本：較快，真實的 P 總分差約 1e-6；一列中有極大值時誤差很大，請用 float32
    assign = solve(-P, warm=False)           # 不估 v，等於 v7
估 v 只用於 n = m 的 float32 方陣 (預設 n >= 1024)，其他輸入自動改用 v7 (相容版)。NaN / inf 的規則同 v7。
n 最大約 4860 (受 48 KB shared memory 限制，v7 相同)，更大會直接報錯。
V100 (Volta) 與較新的 GPU 都能用。文獻與實驗：README_v8.md。
"""
import numpy as np
import cupy as cp
import hungarian_batch_v7_v100 as v7

R = 256                                                 # 粗矩陣的大小
_EST = r"""
#define R 256
#define NS 128
#define NW 8
#define D 8
#define FULL 0xffffffffu
#define BD(t) ((int)((long long)(t) * n / R))
// NaN / inf -> 0 (用位元判斷，fast-math 不會省略)；確保排序的鍵有全序、排列一定完整
__device__ __forceinline__ float fin(float x) { return (__float_as_uint(x) & 0x7f800000u) == 0x7f800000u ? 0.f : x; }
__device__ __forceinline__ float wsum(float x) { for (int h = 16; h; h >>= 1) x += __shfl_xor_sync(FULL, x, h); return x; }
__device__ __forceinline__ float bsum(float x, float* sm) {        // 128 個 thread 的總和
    const int t = threadIdx.x; x = wsum(x); __syncthreads(); if (!(t & 31)) sm[t >> 5] = x; __syncthreads(); x = 0; for (int w = 0; w < NW; ++w) x += sm[w]; return x; }
// 每個 block：一個矩陣的一邊 (side 0 = 列, 1 = 欄)
extern "C" __global__ void embed(const float* C, int n, const int* SI, int pw, float* UU, unsigned short* ORD)
{
    extern __shared__ float sm[];
    const int t = threadIdx.x, side = blockIdx.x & 1, b = blockIdx.x >> 1;
    float* key = sm + 16; unsigned short* pm[2] = {(unsigned short*)(key + n), (unsigned short*)(key + n) + n};
    const float* X = C + (size_t)b * n * n; float* U = UU + (size_t)blockIdx.x * n * D; const int* S = SI + side * NS;
    const int p0 = BD(t), p1 = BD(t + 1);
    float w[D];
    #define RAW(i, s) fin(side ? X[(size_t)S[s] * n + (i)] : X[(size_t)(i) * n + S[s]])
    // 分組看的是 (最大成本 - 成本) 的四次方根：P 有尖峰時，不會只被少數大值主導
    #define EL(i, s) sqrtf(sqrtf(fmaxf(hi - RAW(i, s), 0.f)))
    float hi = -1e30f;
    for (int i = p0; i < p1; ++i) for (int s = 0; s < NS; ++s) hi = fmaxf(hi, RAW(i, s));
    for (int k = 16; k; k >>= 1) hi = fmaxf(hi, __shfl_xor_sync(FULL, hi, k));
    if (!(t & 31)) sm[t >> 5] = hi;
    __syncthreads(); for (int k = 0; k < NW; ++k) hi = fmaxf(hi, sm[k]); __syncthreads();
    { unsigned z = (t + 1) * 2654435761u; z ^= z >> 15; z *= 2246822519u; z ^= z >> 13; for (int k = 0; k < D; ++k) w[k] = (z >> (k + 3)) & 1 ? 1.f : -1.f; }
    float* W = (float*)pm[0];                                      // [NS][D] 暫借 perm 的空間：呼叫端保證至少 4 KB
    for (int it = 0; ; ++it) {
        __syncthreads(); if (t < NS) for (int k = 0; k < D; ++k) W[t * D + k] = w[k]; __syncthreads();
        float mu[D]; for (int k = 0; k < D; ++k) mu[k] = 0;
        for (int i = p0; i < p1; ++i) {
            float u[D]; for (int k = 0; k < D; ++k) u[k] = 0;
            for (int s = 0; s < NS; ++s) { const float x = EL(i, s); 
                #pragma unroll
                for (int k = 0; k < D; ++k) u[k] += x * W[s * D + k]; }
            #pragma unroll
            for (int k = 0; k < D; ++k) { U[(size_t)i * D + k] = u[k]; mu[k] += u[k]; }
        }
        for (int k = 0; k < D; ++k) mu[k] = bsum(mu[k], sm) / n;
        if (it == pw) break;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < D; ++k) w[k] = 0;
        if (t < NS) for (int i = 0; i < n; ++i) { const float x = EL(i, t); const float4 a = *(float4*)(U + (size_t)i * D), c = *(float4*)(U + (size_t)i * D + 4);
            w[0] += x * (a.x - mu[0]); w[1] += x * (a.y - mu[1]); w[2] += x * (a.z - mu[2]); w[3] += x * (a.w - mu[3]);
            w[4] += x * (c.x - mu[4]); w[5] += x * (c.y - mu[5]); w[6] += x * (c.z - mu[6]); w[7] += x * (c.w - mu[7]); }
        for (int k = 0; k < D; ++k) {                              // Gram-Schmidt (做兩次比較穩定)
            for (int r = 0; r < 2; ++r) for (int j = 0; j < k; ++j) { const float d = bsum(w[k] * w[j], sm); w[k] -= d * w[j]; }
            const float q = bsum(w[k] * w[k], sm); w[k] *= q > 1e-37f ? rsqrtf(q) : 0.f;
        }
    }
    __syncthreads();
    for (int p = p0; p < p1; ++p) pm[0][p] = p;
    int cur = 0;
    for (int g = R; g > 1; g >>= 1, cur ^= 1) {                    // 每 g 個 thread 管一段，切成兩半
        __syncthreads();
        const int a = BD(t & ~(g - 1)), e = BD((t | (g - 1)) + 1);
        float s[D], q[D]; for (int k = 0; k < D; ++k) s[k] = q[k] = 0;
        for (int p = p0; p < p1; ++p) { const float* u = U + (size_t)pm[cur][p] * D;
            #pragma unroll
            for (int k = 0; k < D; ++k) { s[k] += u[k]; q[k] += u[k] * u[k]; } }
        int kb = 0; float vb = -1;
        for (int k = 0; k < D; ++k) {
            for (int h = 1; h < g && h < 32; h <<= 1) { s[k] += __shfl_xor_sync(FULL, s[k], h); q[k] += __shfl_xor_sync(FULL, q[k], h); }
            __syncthreads(); if (!(t & 31)) { sm[t >> 5] = s[k]; sm[NW + (t >> 5)] = q[k]; } __syncthreads();
            if (g > 32) { const int w0 = (t & ~(g - 1)) >> 5; s[k] = q[k] = 0; for (int w_ = w0; w_ < w0 + (g >> 5); ++w_) { s[k] += sm[w_]; q[k] += sm[NW + w_]; } }
            const float v = q[k] - s[k] * s[k] / (e - a); if (v > vb) { vb = v; kb = k; }
        }
        for (int p = p0; p < p1; ++p) key[p] = fin(U[(size_t)pm[cur][p] * D + kb]);
        __syncthreads();
        for (int p = p0; p < p1; ++p) { const float x = key[p]; int r = 0;
            for (int z = a; z < p; ++z) r += key[z] <= x;
            for (int z = p + 1; z < e; ++z) r += key[z] < x;
            pm[cur ^ 1][a + r] = pm[cur][p]; }
    }
    __syncthreads();
    for (int p = p0; p < p1; ++p) ORD[(size_t)blockIdx.x * n + p] = pm[cur][p];
}
// 每個 block：一個矩陣的一組列 -> 平均成 M[g][全部欄]，再依欄組平均成 A[g][R]
extern "C" __global__ void aggr(const float* C, int n, const unsigned short* ORD, float* MM, float* AA)
{
    const int t = threadIdx.x, g = blockIdx.x, b = blockIdx.y, T = blockDim.x;
    const float* X = C + (size_t)b * n * n; const unsigned short *o = ORD + (size_t)b * 2 * n, *oc = o + n; float* M = MM + ((size_t)b * R + g) * n;
    const int r0 = BD(g), r1 = BD(g + 1), cpt = (n + T - 1) / T, j0 = t * cpt; const float iv = 1.f / (r1 - r0);
    float s[CPT];
    #pragma unroll
    for (int c = 0; c < CPT; ++c) s[c] = 0;
    for (int r = r0; r < r1; ++r) { const float* x = X + (size_t)o[r] * n;
        #pragma unroll
        for (int c = 0; c < CPT; ++c) if (j0 + c < n) s[c] += x[j0 + c]; }
    #pragma unroll
    for (int c = 0; c < CPT; ++c) if (j0 + c < n) M[j0 + c] = s[c] * iv;
    __syncthreads();
    if (t >= R) return;
    float a = 0; const int p0 = BD(t), p1 = BD(t + 1);
    for (int p = p0; p < p1; ++p) a += M[oc[p]];
    AA[((size_t)b * R + g) * R + t] = a / (p1 - p0);
}

// T = 1024：warp w 管 8 列 (w*8..)，lane l 管 8 欄 (l*8..)；每個 thread 的 64 個值放在暫存器 (16-bit x 2)
extern "C" __global__ __launch_bounds__(1024, 1) void sink(const float* AA, int n, const float* EPS, const int* ITS, int nph, float om, float* FF, float* HH, float* S0)
{
    extern __shared__ float sm[];
    const int t = threadIdx.x, l = t & 31, w = t >> 5, b = blockIdx.x; const float* A = AA + (size_t)b * R * R;
    float *part = sm, *rd = sm + 32 * R;                           // [32][R] 各 warp 的欄部分和；歸約用
    unsigned q[32]; float lo = 1e30f, hi = -1e30f, mu = 0;
    #define EACH _Pragma("unroll") for (int i = 0; i < 8; ++i) _Pragma("unroll") for (int j = 0; j < 8; ++j)
    float raw[8]; 
    _Pragma("unroll") for (int i = 0; i < 8; ++i) { for (int j = 0; j < 8; ++j) raw[j] = A[(w * 8 + i) * R + l * 8 + j]; for (int j = 0; j < 8; ++j) { lo = fminf(lo, raw[j]); hi = fmaxf(hi, raw[j]); mu += raw[j]; } }
    for (int k = 16; k; k >>= 1) { lo = fminf(lo, __shfl_xor_sync(FULL, lo, k)); hi = fmaxf(hi, __shfl_xor_sync(FULL, hi, k)); mu += __shfl_xor_sync(FULL, mu, k); }
    if (!l) { rd[w] = lo; rd[32 + w] = hi; rd[64 + w] = mu; } __syncthreads();
    lo = rd[l]; hi = rd[32 + l]; mu = rd[64 + l];
    for (int k = 16; k; k >>= 1) { lo = fminf(lo, __shfl_xor_sync(FULL, lo, k)); hi = fmaxf(hi, __shfl_xor_sync(FULL, hi, k)); mu += __shfl_xor_sync(FULL, mu, k); }
    mu /= R * R; const float s0 = fmaxf(hi - mu, 1e-30f), qs = fmaxf((hi - lo) / 65535.f, 1e-37f), iq = 1.f / qs;
    _Pragma("unroll") for (int i = 0; i < 8; ++i) _Pragma("unroll") for (int j = 0; j < 4; ++j) {
        const unsigned x = (unsigned)((A[(w * 8 + i) * R + l * 8 + 2 * j] - lo) * iq + .5f), y = (unsigned)((A[(w * 8 + i) * R + l * 8 + 2 * j + 1] - lo) * iq + .5f); q[i * 4 + j] = x | (y << 16); }
    #define QV(i, j) (float)(((j) & 1) ? q[(i) * 4 + (j) / 2] >> 16 : q[(i) * 4 + (j) / 2] & 0xffffu)
    // f, h 放 shared memory：F_ / H_ = 值 (絕對單位)，lm = 質量 (列、欄相同)
    float *F_ = rd + 1024, *H_ = F_ + R, *lm = H_ + R; float e = 1;
    if (t < R) { F_[t] = H_[t] = 0; lm[t] = log2f((float)(BD(t + 1) - BD(t)) / n); }
    __syncthreads();
    for (int ph = 0; ph < nph; ++ph) {
        e = EPS[ph] * s0; const float ie = 1.f / e, qe = qs * ie;
        for (int it = 0; it < ITS[ph]; ++it) {
            float s[8];
            { float g[8]; _Pragma("unroll") for (int j = 0; j < 8; ++j) g[j] = H_[l * 8 + j] * ie + lm[l * 8 + j];
              _Pragma("unroll") for (int i = 0; i < 8; ++i) { float a = 0; const float x0 = F_[w * 8 + i] * ie;
                _Pragma("unroll") for (int j = 0; j < 8; ++j) a += exp2f(fminf(x0 + g[j] - qe * QV(i, j), 100.f));
                _Pragma("unroll") for (int k = 16; k; k >>= 1) a += __shfl_xor_sync(FULL, a, k);
                s[i] = a; } }
            __syncthreads();
            if (l < 8) { float a = 0; _Pragma("unroll") for (int i = 0; i < 8; ++i) a = l == i ? s[i] : a; F_[w * 8 + l] -= om * e * log2f(fmaxf(a, 1e-30f)); }
            __syncthreads();
            _Pragma("unroll") for (int j = 0; j < 8; ++j) s[j] = 0;
            _Pragma("unroll") for (int i = 0; i < 8; ++i) { const float g = F_[w * 8 + i] * ie + lm[w * 8 + i];
                _Pragma("unroll") for (int j = 0; j < 8; ++j) s[j] += exp2f(fminf(g + H_[l * 8 + j] * ie - qe * QV(i, j), 100.f)); }
            _Pragma("unroll") for (int j = 0; j < 8; ++j) part[w * R + j * 32 + l] = s[j];
            __syncthreads();
            { float a = 0; const int c = t & 255, g = (t >> 8) * 8; _Pragma("unroll") for (int k = 0; k < 8; ++k) a += part[(g + k) * R + c]; rd[t] = a; }
            __syncthreads();
            if (t < R) { const int c = (t & 31) * 8 + (t >> 5); H_[c] -= om * e * log2f(fmaxf(rd[t] + rd[256 + t] + rd[512 + t] + rd[768 + t], 1e-30f)); }   // part 的欄 j*32+l 對應真正的欄 l*8+j
            __syncthreads();
        }
    }
    if (t < R) { FF[b * R + t] = F_[t] / e + lm[t]; HH[b * R + t] = H_[t]; }
    if (!t) S0[b] = e;
}
// 展開到每一欄：h[j] = softmin_g (M[g][j] - f[g])；T = 128
extern "C" __global__ void expand(const float* FF, const float* MM, int n, const float* S0, float* V0)
{
    const int t = threadIdx.x, b = blockIdx.x, cpt = CPE, j0 = t * cpt; const float e = S0[b], ie = 1.f / e; const float* M = MM + (size_t)b * R * n;
    float mx[CPE], s[CPE];
    _Pragma("unroll") for (int c = 0; c < CPE; ++c) { mx[c] = -1e30f; s[c] = 0; }
    for (int r = 0; r < R; ++r) { const float fr = FF[b * R + r];
        _Pragma("unroll") for (int c = 0; c < CPE; ++c) if (j0 + c < n) { const float x = fr - M[(size_t)r * n + j0 + c] * ie;
            if (x > mx[c]) { s[c] = s[c] * exp2f(mx[c] - x) + 1.f; mx[c] = x; } else s[c] += exp2f(x - mx[c]); } }
    _Pragma("unroll") for (int c = 0; c < CPE; ++c) if (j0 + c < n) V0[(size_t)b * n + j0 + c] = -e * (mx[c] + log2f(s[c]));
}
// 完整矩陣修正一次：讀一列，正規化後累加到每一欄 (乘性更新)。每個 block 處理 n / NB 列，用 atomic 合併到 ACC
extern "C" __global__ void row1(const float* C, int n, const float* V, const float* S0, float* ACC, float* LOW)
{
    extern __shared__ float sm[];
    const int T = blockDim.x, t = threadIdx.x, nw = T >> 5, b = blockIdx.y, NB = gridDim.x, cpt = CPT, j0 = t * cpt; const float ie = 1.f / S0[b]; const float* X = C + (size_t)b * n * n;
    float v[CPT], acc[CPT], x[CPT];
    _Pragma("unroll") for (int c = 0; c < CPT; ++c) { v[c] = j0 + c < n ? V[(size_t)b * n + j0 + c] : -1e30f; acc[c] = 0; }
    int k = 0; float low = 0;                                      // low = 這個 block 各列 |最小成本| 的總和，給保護用
    for (int i = blockIdx.x; i < n; i += NB, k ^= 1) {
        float mx = -1e30f, s = 0, mn = 1e30f;
        _Pragma("unroll") for (int c = 0; c < CPT; ++c) { const float y = j0 + c < n ? X[(size_t)i * n + j0 + c] : 1e30f; mn = fminf(mn, y); x[c] = j0 + c < n ? (v[c] - y) * ie : -1e30f; mx = fmaxf(mx, x[c]); }
        _Pragma("unroll") for (int h = 16; h; h >>= 1) { mx = fmaxf(mx, __shfl_xor_sync(FULL, mx, h)); mn = fminf(mn, __shfl_xor_sync(FULL, mn, h)); }
        _Pragma("unroll") for (int c = 0; c < CPT; ++c) { x[c] = exp2f(x[c] - mx); s += x[c]; }
        _Pragma("unroll") for (int h = 16; h; h >>= 1) s += __shfl_xor_sync(FULL, s, h);
        if (!(t & 31)) { sm[k * 16 + (t >> 5)] = mx; sm[k * 16 + 8 + (t >> 5)] = s; sm[32 + k * 8 + (t >> 5)] = mn; } __syncthreads();
        float M = -1e30f, Z = 0; _Pragma("unroll") for (int w = 0; w < NWA; ++w) { M = fmaxf(M, sm[k * 16 + w]); mn = fminf(mn, sm[32 + k * 8 + w]); }
        low += fabsf(mn);
        _Pragma("unroll") for (int w = 0; w < NWA; ++w) Z += sm[k * 16 + 8 + w] * exp2f(sm[k * 16 + w] - M);
        const float z = exp2f(mx - M) / Z; _Pragma("unroll") for (int c = 0; c < CPT; ++c) acc[c] += x[c] * z;
    }
    _Pragma("unroll") for (int c = 0; c < CPT; ++c) if (j0 + c < n) atomicAdd(ACC + (size_t)b * n + j0 + c, acc[c]);
    if (!t) atomicAdd(LOW + b, low);
}
"""
_cache = {}


def _rep(s, a, b):
    assert s.count(a) == 1, (s.count(a), a)
    return s.replace(a, b)


def _source(u16, cpt, prefetch, wide):
    """v7 的原始碼加上：初始 v (V0)；16-bit 的刻度用原始成本的範圍、名次用扣掉 v 之後的差距"""
    s = v7.source(False, u16, cpt, prefetch, wide)
    s = _rep(s, "unsigned short* __restrict__ Q, float* __restrict__ SC)", "unsigned short* __restrict__ Q, float* __restrict__ SC, const float* __restrict__ V0)")
    s = _rep(s, "const IN y = (x[c] < big) ? x[c] : big; ", "const IN y = (x[c] < big) ? x[c] - V0[(size_t)blockIdx.y * m + j] : big; ")
    s = _rep(s, "if (y < big && y > hi) hi = y;", "if (x[c] < big && x[c] > hi) hi = x[c]; if (x[c] < lo_) lo_ = x[c];")
    s = _rep(s, "IN x[CPT], m1 = big", "IN lo_ = big; IN x[CPT], m1 = big")
    s = _rep(s, "    const float s = (hi > m1) ? (float)(hi - m1) / 65534.f : 1.f;", """    lo_ = -lo_;
    for (int h = 16; h > 0; h >>= 1) { const IN o = __shfl_xor_sync(FULL, lo_, h); if (o > lo_) lo_ = o; }
    if ((t & 31) == 0) sm[t >> 5] = lo_;
    __syncthreads();
    for (int w = 0; w < nw; ++w) if (sm[w] > lo_) lo_ = sm[w];
    lo_ = -lo_; __syncthreads();
    const float s = (hi > lo_) ? (float)(hi - lo_) / 65534.f : 1.f;""")
    s = _rep(s, "int* __restrict__ OUT, unsigned long long* __restrict__ STEPS)", "int* __restrict__ OUT, unsigned long long* __restrict__ STEPS, const float* __restrict__ V0)")
    return _rep(s, "for (int c = 0; c < CPT; ++c) v[c] = 0;", "for (int c = 0; c < CPT; ++c) v[c] = (j00 + c < m) ? V0[(size_t)blockIdx.x * m + j00 + c] : 0.f;")


def _sap(*key):
    if key not in _cache:
        mod = cp.RawModule(code=_source(*key))
        _cache[key] = mod.get_function("prep7"), mod.get_function("sap7")
    return _cache[key]


def _est(n):
    if n not in _cache:
        s = _EST.replace("CPE", str((n + 127) // 128)).replace("CPT", str((n + 255) // 256)).replace("NWA", "8")
        mod, k = cp.RawModule(code=s, options=("--use_fast_math",)), {}
        for f in ("embed", "aggr", "sink", "expand", "row1"):   # sink 用 __launch_bounds__ 限制成 64 個暫存器，才能開 1024 threads
            k[f] = mod.get_function(f)
        g = np.random.default_rng(5)                          # 固定的抽樣：16 段 x 8 個連續的行、128 列
        a = np.sort(g.choice(n // 8, 16, replace=False))
        k["sample"] = np.stack([(a[:, None] * 8 + np.arange(8)).ravel(), np.sort(g.choice(n, 128, replace=False))]).astype(np.int32)
        _cache[n] = k
    return _cache[n]


# (epsilon / 平均成本, 次數)：32 開始每次減半，1 以下每次乘 0.7。P 有尖峰時要從高溫開始才會收斂
SCHEDULE = tuple((2.0 ** i, 4) for i in range(5, 0, -1)) + tuple((0.7 ** i, 8) for i in range(14))
LIMIT = 1e4                                             # 保護：最大的 |v| 超過「各列 |最小成本| 的平均」的幾倍就不用
MIN_N = 1024                                            # 自動模式：n 更小時估 v 不划算 (512 實測較慢)


def estimate(c, schedule=SCHEDULE, omega=1.5, power=1, refine=1, limit=LIMIT):
    """估行對偶變數 v。c: (B, n, n) cupy float32，n >= 256。回傳 (B, n) float32"""
    B, n, _ = c.shape
    k, i32 = _est(n), np.int32
    order = cp.empty((2 * B, n), cp.uint16)
    k["embed"]((2 * B,), (256,), (c, i32(n), cp.asarray(k["sample"]), i32(power), cp.empty((2 * B, n, 8), cp.float32), order), shared_mem=4 * n + max(4 * n, 4096) + 80)
    M, A = cp.empty((B, R, n), cp.float32), cp.empty((B, R, R), cp.float32)
    k["aggr"]((R, B), (256,), (c, i32(n), order, M, A))
    f, h, e, v = cp.empty((B, R), cp.float32), cp.empty((B, R), cp.float32), cp.empty(B, cp.float32), cp.empty((B, n), cp.float32)
    eps, its = cp.asarray([x * np.log(2) for x, _ in schedule], cp.float32), cp.asarray([x for _, x in schedule], cp.int32)
    k["sink"]((B,), (1024,), (A, i32(n), eps, its, i32(len(schedule)), np.float32(omega), f, h, e), shared_mem=4 * (32 * 256 + 1024 + 768))
    k["expand"]((B,), (128,), (f, M, i32(n), e, v))
    low = None if refine else cp.abs(c.min(2)).sum(1)
    for _ in range(refine):
        acc, low = cp.zeros((B, n), cp.float32), cp.zeros(B, cp.float32)
        k["row1"]((16, B), (256,), (c, i32(n), v, e, acc, low), shared_mem=192)
        v -= e[:, None] * cp.log2(cp.maximum(acc, 1e-30))
    # 從 v = 0 開始 (和 v7 相同)：估不出來 (NaN / inf)，或 v 太大、float32 會捨掉有意義的小數 (例如用 1e6 表示禁止配對)
    ok = cp.isfinite(v).all(1) & (cp.abs(v).max(1) <= limit * low / n)
    return cp.where(ok[:, None], v, cp.float32(0))


def solve(cost, bits=None, warm=None, v0=None, threads=None, prefetch=None, steps=None, chunk=None):
    """
    bits  : None = 搜尋時讀 float32；16 = 讀 16-bit 成本
    warm  : None = n >= 1024 才估 v；True = n >= 256 都估；False = 不估 (等於 v7)
    v0    : 直接給 (B, n) 的初始 v，不再估計。大小要和成本相近：太大時 float32 會捨掉小數，這裡不檢查
    chunk : 每批幾個矩陣；None = 依剩餘顯存決定
    其他參數同 v7
    """
    if isinstance(cost, cp.ndarray):
        c = cost
    elif hasattr(cost, "__dlpack__") and not isinstance(cost, np.ndarray):
        c = cp.from_dlpack(cost)
    else:
        c = cp.asarray(cost)
    B, n, m = c.shape
    if c.dtype != cp.float32 or n != m or n < R or n > 32766 or B == 0 or not (v0 is not None or (n >= MIN_N if warm is None else warm)):
        assert v0 is None, "v0 只能用於 256 <= n = m 的 float32 方陣"
        return v7.solve(c, bits=bits, threads=threads, prefetch=prefetch, steps=steps, chunk=chunk)
    c = cp.ascontiguousarray(c)
    if chunk is None:
        free = cp.cuda.runtime.memGetInfo()[0] + cp.get_default_memory_pool().free_bytes()
        chunk = max(1, int(free * 0.5 / (n * m * 2 if bits == 16 else (4 * R + 100) * n)))
    T = threads or 128
    T = max(32, min(T, 32 * ((m + 31) // 32), 1024))
    cpt, u16 = (m + T - 1) // T, bits == 16
    pk, sk = _sap(u16, cpt, bool(prefetch), m == cpt * T)
    null, out = np.uint64(0), cp.empty((B, n), cp.int32)
    for i in range(0, B, chunk):
        x = c[i:i + chunk]
        b = len(x)
        v = estimate(x) if v0 is None else cp.ascontiguousarray(cp.asarray(v0[i:i + chunk], cp.float32))
        gap = cp.empty((b, n), cp.float32)
        Q, S = (cp.empty((b, n, m), cp.uint16), cp.empty((b, n), cp.float32)) if u16 else (null, null)
        pk((n, b), (T,), (x, np.int32(m), gap, Q, S, v), shared_mem=96 * 4)
        sk((b,), (T,), (Q if u16 else x, S, gap, np.int32(n), np.int32(m), out[i:i + b], null if steps is None else steps[i:i + b], v),
           shared_mem=v7.shared_bytes(n, m, 4))
        del Q, S
    return out
