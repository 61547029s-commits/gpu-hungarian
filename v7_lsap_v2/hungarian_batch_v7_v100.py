"""
GPU 批次 Hungarian v7 的 V100 (Volta, compute capability 7.0) 相容版。演算法、介面、答案和 hungarian_batch_v7.py 相同。

和原版的差別只在「找最小值」：V100 沒有 __reduce_min_sync (需要 8.0 以上)，改用 warp shuffle：
  - (值, 編號) 一起歸約：5 輪 shuffle 同時得到最小值和它的編號；直接替換指令則要前後兩次、共 10 輪
  - 各 warp 的結果合併時只需 log2(warp 數) 輪 (4 個 warp 2 輪、8 個 warp 3 輪)
sm_80 以上的 GPU 會自動改用原本的硬體指令，所以同一份檔案兩種卡都能用。

    from hungarian_batch_v7_v100 import solve
    assign = solve(-P)                       # float32 或 float64 (依輸入)，(B, n, m) -> (B, n) cupy int32
    assign = solve(-P, bits=16)              # 16-bit 成本：真實的 P 總分差約 1e-6 (見下)，讀取量減半
輸入：n <= m，最小化。NaN 或 +inf 視為不可配對；沒有完整配對時該矩陣輸出 -1
大小上限 (每個矩陣的工作空間要放進 48 KB shared memory)：方陣 float32 / 16-bit 約 4862、float64 約 3454，超過會報錯。
16-bit 的誤差：每列的 (最大 - 最小) 切成 65534 格，一列中有極大值時，小的成本就分不出來。
真實的 P 總分差約 1e-6；但 1024x1024 均勻亂數中只要一格是 1e6，總分 1.67 就會多出 0.48。這種矩陣請用 float32。
不可配對的格子請填 inf 並用 float32 / float64，不要填很大的數
(16-bit 不支援不可配對：矩陣中只要有 NaN / inf 就輸出 -1)。
軟體：cupy-cuda12x (CUDA 13 已不支援 V100)、驅動 R580 以下。測試：test_v8.py --v100、verify_v8.py --v100
"""
import numpy as np
import cupy as cp

_SRC = r"""
#define CPT __CPT__
#define DBL __DBL__        // 成本是 double
#define U16 __U16__        // 搜尋時讀 16-bit 成本
#define PF  __PF__
#define FULL 0xffffffffu
#define NONE 0xffffffffu
#define HWRED (__CUDA_ARCH__ >= 800)                          // 有沒有 __reduce_min_sync
#if DBL
typedef double IN;
#else
typedef float IN;
#endif
#if DBL && !U16
typedef double REAL;
#else
typedef float REAL;
#endif
#if U16
typedef unsigned short QT;
#else
typedef IN QT;
#endif
#define BIG ((REAL)1e30)

#define BIG_KEYLIM ((REAL)9e29)                                // 小於這個值才算可配對
// 比較用的保序整數鍵 (a < b <=> key(a) < key(b))，warp 內最小值用硬體歸約：float 1 次，double 高、低 32 位元各 1 次
#if DBL && !U16
typedef unsigned long long KEY;
__device__ __forceinline__ KEY to_key(double d) { const KEY u = (KEY)__double_as_longlong(d); return (u >> 63) ? ~u : (u | (1ull << 63)); }
__device__ __forceinline__ double from_key(KEY u) { return __longlong_as_double((long long)((u >> 63) ? (u & ~(1ull << 63)) : ~u)); }
#if HWRED
__device__ __forceinline__ KEY warp_min(KEY u) {
    const unsigned hi = __reduce_min_sync(FULL, (unsigned)(u >> 32));
    const unsigned lo = __reduce_min_sync(FULL, (unsigned)(u >> 32) == hi ? (unsigned)u : NONE);
    return ((KEY)hi << 32) | lo;
}
#endif
#define RMIN(a, b) fmin(a, b)
#else
typedef unsigned KEY;
__device__ __forceinline__ KEY to_key(float f) { const unsigned u = __float_as_uint(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
__device__ __forceinline__ float from_key(KEY u) { return __uint_as_float((u & 0x80000000u) ? (u & 0x7fffffffu) : ~u); }
#if HWRED
__device__ __forceinline__ KEY warp_min(KEY u) { return __reduce_min_sync(FULL, u); }
#endif
#define RMIN(a, b) fminf(a, b)
#endif
#if !HWRED
// (值, 編號) 一起取最小：先比值，同值取編號小的。h0 = 16 為整個 warp；只有前 2 * h0 個 lane 不同時可以少幾輪
__device__ __forceinline__ void warp_argmin(KEY& v, unsigned& k, int h0) {
    for (int h = h0; h > 0; h >>= 1) {
        const KEY ov = __shfl_xor_sync(FULL, v, h); const unsigned ok = __shfl_xor_sync(FULL, k, h);
        const bool lt = ov < v || (ov == v && ok < k);
        v = lt ? ov : v; k = lt ? ok : k;
    }
}
#endif

// 每個 block 處理一列：算 (次佳 - 最佳)，需要時轉成 16-bit
extern "C" __global__ void prep7(const IN* __restrict__ A, int m, float* __restrict__ GAP, unsigned short* __restrict__ Q, float* __restrict__ SC)
{
    extern __shared__ IN sm[];
    const int T = blockDim.x, t = threadIdx.x, nw = T >> 5;
    const size_t row = blockIdx.x + (size_t)blockIdx.y * gridDim.x;
    const IN* a = A + row * m;
    const IN big = (IN)1e30;
    IN x[CPT], m1 = big, m2 = big, hi = -big;
    #pragma unroll
    for (int c = 0; c < CPT; ++c) {
        const int j = t * CPT + c;
        x[c] = (j < m) ? a[j] : big;
        const IN y = (x[c] < big) ? x[c] : big;               // NaN / inf -> big
        if (y < m1) { m2 = m1; m1 = y; } else if (y < m2) m2 = y;
        if (y < big && y > hi) hi = y;
    }
    #pragma unroll
    for (int h = 16; h > 0; h >>= 1) {
        const IN o1 = __shfl_xor_sync(FULL, m1, h), o2 = __shfl_xor_sync(FULL, m2, h), oh = __shfl_xor_sync(FULL, hi, h);
        if (o1 < m1) { m2 = (o2 < m1) ? o2 : m1; m1 = o1; } else if (o1 < m2) m2 = o1;
        if (oh > hi) hi = oh;
    }
    if ((t & 31) == 0) { const int w = t >> 5; sm[w] = m1; sm[32 + w] = m2; sm[64 + w] = hi; }
    __syncthreads();
    m1 = m2 = big; hi = -big;
    for (int w = 0; w < nw; ++w) {
        const IN o1 = sm[w], o2 = sm[32 + w];
        if (o1 < m1) { m2 = (o2 < m1) ? o2 : m1; m1 = o1; } else if (o1 < m2) m2 = o1;
        if (sm[64 + w] > hi) hi = sm[64 + w];
    }
    if (t == 0) GAP[row] = (m2 < big) ? (float)(m2 - m1) : 1e30f;
#if U16
    __syncthreads();
    const float s = (hi > m1) ? (float)(hi - m1) / 65534.f : 1.f;
    int bad = 0;                                              // 16-bit 不能表示「不可配對」：有 NaN / inf 就標記整個矩陣
    #pragma unroll
    for (int c = 0; c < CPT; ++c) if (t * CPT + c < m && !(x[c] < big)) bad = 1;
    bad = __any_sync(FULL, bad);
    if ((t & 31) == 0) sm[t >> 5] = (IN)bad;                  // sm 的前一次讀取已結束 (下面先同步)
    __syncthreads();
    for (int w = 0; w < nw; ++w) if (sm[w] > (IN)0) bad = 1;
    if (t == 0) SC[row] = bad ? 1.f : -s;
    #pragma unroll
    for (int c = 0; c < CPT; ++c) {
        const int j = t * CPT + c;                            
        if (j < m) { const float q = (float)(hi - x[c]) / s + 0.5f; Q[row * m + j] = (unsigned short)fminf(fmaxf(q, 0.f), 65535.f); }
    }
#endif
}

extern "C" __global__ void sap7(const QT* __restrict__ Q, const float* __restrict__ SC, const float* __restrict__ GAP, int n, int m,
                                int* __restrict__ OUT, unsigned long long* __restrict__ STEPS)
{
    extern __shared__ double smem[];
    const int T = blockDim.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nw = T >> 5, j00 = tid * CPT;
#if !HWRED
    int hw = 1; while (2 * hw < nw) hw <<= 1;                  // warp 之間合併的第一輪距離
#endif
    REAL* u = (REAL*)smem;                                    // [n]
    KEY* rv = (KEY*)(u + n);                                         // [2][32] 各 warp 的最小值 (雙緩衝)
    unsigned* rk = (unsigned*)(rv + 64);                      // [2][32]
    unsigned short* p = (unsigned short*)(rk + 64);           // [m] 行 -> 列 (0xffff = 無)
    unsigned short* way = p + m;                              // [m]
    unsigned short* ord = way + m;                            // [n] 處理順序
    const QT* qa = Q + (size_t)blockIdx.x * n * m;
    int* out = OUT + (size_t)blockIdx.x * n;

    if (GAP != nullptr) {                                     // 名次排序：差距小的先
        float* g = (float*)u;
        for (int i = tid; i < n; i += T) g[i] = GAP[(size_t)blockIdx.x * n + i];
        __syncthreads();
        for (int i = tid; i < n; i += T) {
            const float gi = g[i]; int r = 0;
            for (int k = 0; k < n; ++k) r += (g[k] < gi) || (g[k] == gi && k < i);
            ord[r] = (unsigned short)i;
        }
    } else for (int i = tid; i < n; i += T) ord[i] = (unsigned short)i;
    __syncthreads();
    for (int j = tid; j < m; j += T) p[j] = 0xffff;
    for (int i = tid; i < n; i += T) { u[i] = 0; out[i] = -1; }
    REAL v[CPT];
    #pragma unroll
    for (int c = 0; c < CPT; ++c) v[c] = 0;
#if U16
    if (tid == 0) rk[0] = 0;
    __syncthreads();
    for (int i = tid; i < n; i += T) if (SC[(size_t)blockIdx.x * n + i] > 0.f) rk[0] = 1;
    __syncthreads();
    if (rk[0]) return;                                        // 輸入有 NaN / inf，OUT 保持 -1
#endif
    __syncthreads();

#if PF
#define PREFETCH(I) { const char* r_ = (const char*)(qa + (size_t)(I) * m); const int nb_ = m * (int)sizeof(QT); \
    for (int o_ = lane * 32; o_ < nb_; o_ += 1024) asm volatile("prefetch.global.L1 [%0];" :: "l"(r_ + o_)); }
#endif
#define LOAD(I) { const QT* r = qa + (size_t)(I) * m; __LOADQ__ }
    unsigned long long nst = 0;
    unsigned last = NONE;
    for (int t = 0; t < n; ++t) {
        const int i = ord[t];
        REAL act[CPT], fin[CPT], nb[CPT];                     // 未確定的距離、已確定的距離、-v (用過的行 = BIG)
        unsigned ck[CPT]; int wy[CPT]; QT x[CPT];
#if PF
        if (warp == 0 && t + 1 < n) PREFETCH(ord[t + 1])
#endif
        #pragma unroll
        for (int c = 0; c < CPT; ++c) {
            const int j = j00 + c;
            const unsigned pj = (j < m) ? p[j] : 0xffffu;
            act[c] = BIG; fin[c] = BIG; wy[c] = 0xffff; nb[c] = (j < m) ? -v[c] : BIG;
            ck[c] = (pj != 0xffffu ? (1u << 30) : 0u) | ((unsigned)j << 15) | (pj & 0x7fffu);
        }
        REAL mv = 0; int i0 = i, j0 = 0xffff;
        LOAD(i0)
#if U16
        float s = SC[(size_t)blockIdx.x * n + i0];
#endif
        while (true) {
            ++nst;
            const REAL base = mv - u[i0];
            REAL bv = BIG_KEYLIM;                             // 沒有可配對的行時 k 會是 NONE，自然跳出迴圈
            #pragma unroll
            for (int c = 0; c < CPT; ++c) {
#if U16
                const REAL r = (float)x[c] * s + (base + nb[c]);
#else
                const REAL r = x[c] + (base + nb[c]);
#endif
                const bool lt = r < act[c];
                wy[c] = lt ? j0 : wy[c]; act[c] = lt ? r : act[c];
                bv = RMIN(bv, act[c]);
            }
            unsigned k = NONE;
#if HWRED
            KEY kv = warp_min(to_key(bv));
            bv = from_key(kv);
            #pragma unroll
            for (int c = 0; c < CPT; ++c) k = (act[c] == bv) ? min(k, ck[c]) : k;
            k = __reduce_min_sync(FULL, k);
#else
            #pragma unroll
            for (int c = 0; c < CPT; ++c) k = (act[c] == bv) ? min(k, ck[c]) : k;
            KEY kv = to_key(bv + (REAL)0);                    // + 0：把 -0.0 變成 +0.0，兩者的鍵才相同
            warp_argmin(kv, k, 16);
#endif
#if PF
            { const unsigned q = k & 0x7fffu; if (q != 0x7fffu && q != last) { last = q; PREFETCH(q) } }
#endif
            if (nw > 1) {
                const int b = (int)(nst & 1) * 32;
                if (lane == 0) { rk[b + warp] = k; rv[b + warp] = kv; }
                __syncthreads();
#if HWRED
                const KEY lv = (lane < nw) ? rv[b + lane] : ~(KEY)0;
                const unsigned lk = (lane < nw) ? rk[b + lane] : NONE;
                kv = warp_min(lv);
                k = __reduce_min_sync(FULL, lv == kv ? lk : NONE);
#else
                const int l = lane & (2 * hw - 1);            // 每 2 * hw 個 lane 各自讀一份，不必再廣播
                kv = (l < nw) ? rv[b + l] : ~(KEY)0; k = (l < nw) ? rk[b + l] : NONE;
                warp_argmin(kv, k, hw);
#endif
            }
            mv = from_key(kv);
            const int j1 = (int)((k >> 15) & 0x7fffu), pj = ((k & 0x7fffu) == 0x7fffu) ? -1 : (int)(k & 0x7fffu);
            if (pj >= 0) {
                LOAD(pj)
#if U16
                s = SC[(size_t)blockIdx.x * n + pj];
#endif
            }
            if ((unsigned)(j1 - j00) < CPT) {
                #pragma unroll
                for (int c = 0; c < CPT; ++c) if (j00 + c == j1) { fin[c] = act[c]; act[c] = BIG; nb[c] = BIG; way[j1] = (unsigned short)wy[c]; }
            }
            j0 = j1;
            if (pj < 0) break;
            i0 = pj;
        }
        if (!(mv < BIG_KEYLIM)) {                             // 整個 block 一致：這一列沒有可配對的行
            __syncthreads();
            for (int q = tid; q < n; q += T) out[q] = -1;
            return;
        }
        #pragma unroll
        for (int c = 0; c < CPT; ++c) if (fin[c] < BIG) {
            const REAL d = mv - fin[c];
            v[c] -= d;
            const unsigned pj = p[j00 + c];
            if (pj != 0xffffu) u[pj] += d;
        }
        if (tid == 0) u[i] += mv;
        __syncthreads();
        if (tid == 0) {
            int j = j0;
            while (true) { const int jp = way[j]; if (jp == 0xffff) { p[j] = (unsigned short)i; break; } p[j] = p[jp]; j = jp; }
        }
        __syncthreads();
    }
    if (STEPS != nullptr && tid == 0) STEPS[blockIdx.x] = nst;
    for (int j = tid; j < m; j += T) if (p[j] != 0xffff) out[p[j]] = j;
}
"""
_cache = {}


def _load_code(size, cpt, wide):
    """一個 thread 連續的 cpt 欄用一次寬讀取 (需要對齊)"""
    if wide and size == 2 and cpt == 2:
        return "const unsigned w = *(const unsigned*)(r + j00); x[0] = w; x[1] = w >> 16;"
    if wide and size == 2 and cpt == 4:
        return "const uint2 w = *(const uint2*)(r + j00); x[0] = w.x; x[1] = w.x >> 16; x[2] = w.y; x[3] = w.y >> 16;"
    if wide and size == 4 and cpt in (2, 4):
        return f"const float{cpt} w = *(const float{cpt}*)(r + j00); " + " ".join(f"x[{i}] = w.{'xyzw'[i]};" for i in range(cpt))
    if wide and size == 8 and cpt in (2, 4):
        return " ".join(f"{{ const double2 w = *(const double2*)(r + j00 + {i}); x[{i}] = w.x; x[{i + 1}] = w.y; }}" for i in range(0, cpt, 2))
    return '_Pragma("unroll") for (int c = 0; c < CPT; ++c) x[c] = (j00 + c < m) ? r[j00 + c] : (QT)0;'


def source(dbl, u16, cpt, prefetch, wide):
    size = 2 if u16 else 8 if dbl else 4
    return (_SRC.replace("__CPT__", str(cpt)).replace("__DBL__", str(int(dbl))).replace("__U16__", str(int(u16)))
            .replace("__PF__", str(int(prefetch))).replace("__LOADQ__", _load_code(size, cpt, wide)))


def _kernels(*key):
    if key not in _cache:
        mod = cp.RawModule(code=source(*key))                 # 不用 fast-math，NaN 的處理才正確
        _cache[key] = mod.get_function("prep7"), mod.get_function("sap7")
    return _cache[key]


def bandwidth_per_sm():
    """每個 SM 分到的顯存頻寬 GB/s (由時脈和匯流排寬度推算)：RTX 3050 Ti 約 9，H100 SXM 約 25"""
    a = cp.cuda.Device().attributes
    return a["MemoryClockRate"] * 1e3 * 2 * a["GlobalMemoryBusWidth"] / 8 / 1e9 / a["MultiProcessorCount"]


SHARED_MAX = 48 * 1024                                    # CUDA 每個 block 的 shared memory 上限


def shared_bytes(n, m, itemsize):
    return n * itemsize + 64 * itemsize + 64 * 4 + 2 * (2 * m + n) + 16


def solve(cost, bits=None, order=True, prefetch=None, threads=None, steps=None, chunk=None):
    """
    bits     : None = 用輸入的精度 (float32 / float64)；16 = 搜尋時讀 16-bit 成本
    order    : True = 猶豫的列先處理；False = 原順序 (float32 時答案和 v4 逐位元相同)
    prefetch : None = 頻寬有剩時開啟 (每個 SM 平均 <= 1.5 個矩陣；每個 SM 頻寬 >= 15 GB/s 的 GPU 為 <= 5 個)
    threads  : 每個矩陣的 thread 數；None = 自動
    chunk    : 每批幾個矩陣；None = 自動 (float 全部一起，16-bit 看剩餘顯存)
    """
    if isinstance(cost, cp.ndarray):
        c = cost
    elif hasattr(cost, "__dlpack__") and not isinstance(cost, np.ndarray):
        c = cp.from_dlpack(cost)
    else:
        c = cp.asarray(cost)
    if c.dtype not in (cp.float32, cp.float64):
        c = c.astype(cp.float32)
    c = cp.ascontiguousarray(c)
    B, n, m = c.shape
    isz = 8 if c.dtype == cp.float64 and bits != 16 else 4
    if not n <= m <= 32766 or shared_bytes(n, m, isz) > SHARED_MAX:
        raise ValueError(f"矩陣 {n} x {m} 不支援：需要 n <= m，且工作空間 {shared_bytes(n, m, isz)} bytes <= {SHARED_MAX} (方陣上限：float32 / 16-bit 4862、float64 3454)")
    out = cp.empty((B, n), cp.int32)
    if B == 0 or n == 0:
        return out
    per_sm = B / cp.cuda.Device().attributes["MultiProcessorCount"]
    pf = per_sm <= (5 if bandwidth_per_sm() >= 15 else 1.5) if prefetch is None else bool(prefetch)
    T = threads or (256 if per_sm <= 1.5 else 128)
    T = max(32, min(T, 32 * ((m + 31) // 32), 1024))
    cpt = (m + T - 1) // T
    u16, dbl = bits == 16, c.dtype == cp.float64
    pk, sk = _kernels(dbl, u16, cpt, pf, m == cpt * T)
    null = np.uint64(0)
    if chunk is None:                                         # 只有 16-bit 需要大量暫存空間：最多用剩餘顯存的一半
        pool = cp.get_default_memory_pool()
        chunk = max(1, int((cp.cuda.runtime.memGetInfo()[0] + pool.free_bytes()) * 0.5 / (n * m * 2))) if u16 else B
    b = min(B, chunk)
    gap = cp.empty((b, n), cp.float32) if (order or u16) else null
    Q, S = (cp.empty((b, n, m), cp.uint16), cp.empty((b, n), cp.float32)) if u16 else (null, null)
    isz = 8 if dbl and not u16 else 4
    for i in range(0, B, b):
        k = min(b, B - i)
        if order or u16:
            pk((n, k), (T,), (c[i:i + k], np.int32(m), gap, Q, S), shared_mem=96 * c.dtype.itemsize)
        sk((k,), (T,), (Q if u16 else c[i:i + k], S, gap if order else null, np.int32(n), np.int32(m), out[i:i + k],
                        steps[i:i + k] if steps is not None else null), shared_mem=shared_bytes(n, m, isz))
    return out
