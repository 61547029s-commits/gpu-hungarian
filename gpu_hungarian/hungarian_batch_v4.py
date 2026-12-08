"""
GPU 批次 Hungarian v4：一個 CUDA block 解一個矩陣，B 個矩陣同時在 GPU 上算。
重點是縮短每個 Dijkstra 步驟 (最短增廣路徑的一步) 的延遲。

每一步的關鍵路徑 = 讀下一列 (global memory) -> 更新 minv -> block 內找最小值 -> 決定下一列。
和 v2 (hungarian_batch_v2.py) 相比：

  1. 先讀再算、提前讀下一列：決定下一列後所有 thread 立刻發出讀取，每列 CPT 個元素一次發出。
  2. 延遲更新對偶變數 (和 SciPy 相同)：Dijkstra 期間 u、v 都不動，minv 存「到根的絕對距離」，
     找到增廣路徑後才一次更新 u、v。每一步不再需要 v -= delta、u[p[j]] += delta、minv -= delta，
     也不需要「u 更新完才能讀 u[i0]」的同步。
  3. 每一步只同步 1 次：每個 warp 把自己的最小值寫進 shared memory (雙緩衝)，同步後每個 warp
     自己再歸約一次，所有 thread 都得到答案，不需要 warp 0 算完再廣播。每個矩陣只用 1 個 warp 時完全不用同步。
  4. Ampere (sm_80+) 用 __reduce_min_sync 硬體指令做 warp 內最小值 (float32)：
     值轉成保序的 32-bit 整數，2 個指令取代 10 次 shuffle + 5 輪比較。float64 或舊 GPU 用 shuffle。
  5. 把 p[j] 包進歸約的 key：key = (已配對旗標, 行 j, 配對的列 p[j])，歸約完直接得到下一列，
     不必再讀一次 shared memory (n, m <= 32767 時)。
  6. 同分規則：值小優先，同值時「沒配對的行」優先 (和 SciPy 相同)，再同時行編號小的優先。
     v2 同分時只選編號最小的行，遇到大量同分 (例如整數成本) 增廣路徑會變得很長。

用法：
    from gpu_hungarian.hungarian_batch_v4 import solve
    assign = solve(cost)      # cost: (B, n, m) cupy / torch CUDA / numpy，n <= m，最小化
                              # 回傳 (B, n) cupy int32，assign[b, i] = 第 b 個矩陣中第 i 列分配到的行
    最大化總機率 P 時用 cost = -P (float32 下不要用 1-P：P 很小時 1-P 會失去精度而產生同分)
"""
import numpy as np
import cupy as cp

_SRC = r"""
#define REAL  __REAL__
#define CPT   __CPT__
#define PACK  __PACK__
#define INF_R ((REAL)1e30)
#define FULL  0xffffffffu
#define NONE  0xffffffffu
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800) && __ISFLOAT__
#define REDUX 1
#else
#define REDUX 0
#endif

// float -> 保序的 unsigned (a < b  <=>  f2key(a) < f2key(b))
__device__ __forceinline__ unsigned f2key(float f) {
    unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
__device__ __forceinline__ float key2f(unsigned k) {
    return __uint_as_float((k & 0x80000000u) ? (k & 0x7fffffffu) : ~k);
}
__device__ __forceinline__ void take_min(REAL &v, unsigned &k, REAL ov, unsigned ok) {
    if (ov < v || (ov == v && ok < k)) { v = ov; k = ok; }
}

extern "C" __global__
void hungarian_v4(const REAL* __restrict__ A, int n, int m, int* __restrict__ OUT,
                  unsigned long long* __restrict__ STEPS, const int* __restrict__ ORD)
{
    extern __shared__ unsigned char smem[];
    const int T = blockDim.x;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarps = T >> 5;
    REAL* u       = (REAL*)smem;                      // [n]   列的位勢
    int*  p       = (int*)(u + n);                    // [m]   行 j 分配給哪一列 (-1 = 無)
    int*  way     = p + m;                            // [m]   增廣路徑上的前一行 (-1 = 根)
    REAL* red_v   = (REAL*)(way + m);                 // [2][32] 跨 warp 歸約 (雙緩衝)
    unsigned* red_k = (unsigned*)(red_v + 64);        // [2][32]

    const REAL* a = A + (size_t)blockIdx.x * n * m;

    REAL v[CPT];
    #pragma unroll
    for (int c = 0; c < CPT; ++c) v[c] = 0;
    for (int j = tid; j < m; j += T) p[j] = -1;
    for (int i = tid; i < n; i += T) u[i] = 0;
    __syncthreads();

    const int* ord = (ORD != nullptr) ? ORD + (size_t)blockIdx.x * n : nullptr;
    unsigned long long nsteps = 0;
    for (int k = 0; k < n; ++k) {
        const int i = (ord != nullptr) ? ord[k] : k;     // 這次要配對的列 (處理順序可指定)
        REAL spc[CPT];                                    // 到根的最短距離 (絕對值，Dijkstra 期間不平移)
        unsigned ck[CPT];                                 // 歸約用的 key：(已配對, j[, p[j]])
        bool used[CPT];
        #pragma unroll
        for (int c = 0; c < CPT; ++c) {
            const int j = tid + c * T;
            const int pj = (j < m) ? p[j] : -1;
            spc[c] = INF_R;
            used[c] = (j >= m);                           // 超出範圍的位置當作已使用，迴圈內不必檢查 j < m
#if PACK
            ck[c] = (pj >= 0 ? (1u << 30) : 0u) | ((unsigned)j << 15) | (pj >= 0 ? (unsigned)pj : 0x7fffu);
#else
            ck[c] = (pj >= 0 ? (1u << 30) : 0u) | (unsigned)j;
#endif
        }
        REAL minVal = 0;
        int i0 = i, j0 = -1;
        REAL x[CPT];
        {
            const REAL* row = a + (size_t)i0 * m;
            #pragma unroll
            for (int c = 0; c < CPT; ++c) { const int j = tid + c * T; x[c] = (j < m) ? row[j] : INF_R; }
        }

        while (true) {
            ++nsteps;
            // base 在讀入 x 之前就能算好；x 到了只剩一次加法
            const REAL base = minVal - u[i0];
            REAL bv = INF_R; unsigned bk = NONE;
            #pragma unroll
            for (int c = 0; c < CPT; ++c) {
                if (!used[c]) {
                    const REAL r = x[c] + (base - v[c]);
                    if (r < spc[c]) { spc[c] = r; way[tid + c * T] = j0; }
                    take_min(bv, bk, spc[c], ck[c]);
                }
            }
            // ---- warp 內歸約：所有 lane 都得到 warp 的最小值 ----
#if REDUX
            unsigned wv = __reduce_min_sync(FULL, f2key(bv));
            unsigned wk = __reduce_min_sync(FULL, f2key(bv) == wv ? bk : NONE);
#else
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                take_min(bv, bk, __shfl_xor_sync(FULL, bv, off), __shfl_xor_sync(FULL, bk, off));
            unsigned wk = bk;
#endif
            // ---- 跨 warp：寫入雙緩衝，同步 1 次，每個 warp 自己再歸約 ----
            if (nwarps > 1) {
                const int buf = (int)(nsteps & 1) * 32;
#if REDUX
                if (lane == 0) { red_k[buf + warp] = wk; ((unsigned*)red_v)[buf + warp] = wv; }
                __syncthreads();
                const unsigned lv = (lane < nwarps) ? ((unsigned*)red_v)[buf + lane] : NONE;
                const unsigned lk = (lane < nwarps) ? red_k[buf + lane] : NONE;
                wv = __reduce_min_sync(FULL, lv);
                wk = __reduce_min_sync(FULL, lv == wv ? lk : NONE);
#else
                if (lane == 0) { red_k[buf + warp] = bk; red_v[buf + warp] = bv; }
                __syncthreads();
                bv = (lane < nwarps) ? red_v[buf + lane] : INF_R;
                bk = (lane < nwarps) ? red_k[buf + lane] : NONE;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    take_min(bv, bk, __shfl_xor_sync(FULL, bv, off), __shfl_xor_sync(FULL, bk, off));
                wk = bk;
#endif
            }
#if REDUX
            minVal = key2f(wv);
#else
            minVal = bv;
#endif
#if PACK
            const int j1 = (int)((wk >> 15) & 0x7fffu);
            const int pj = ((wk & 0x7fffu) == 0x7fffu) ? -1 : (int)(wk & 0x7fffu);
#else
            const int j1 = (int)(wk & 0x3fffffffu);
            const int pj = p[j1];
#endif
            // 下一列立刻發出讀取
            if (pj >= 0) {
                const REAL* row = a + (size_t)pj * m;
                #pragma unroll
                for (int c = 0; c < CPT; ++c) { const int j = tid + c * T; x[c] = (j < m) ? row[j] : INF_R; }
            }
            #pragma unroll
            for (int c = 0; c < CPT; ++c)
                if (tid + c * T == j1) used[c] = true;
            j0 = j1;
            if (pj < 0) break;                            // 找到沒配對的行 (整個 block 一致)
            i0 = pj;
        }

        // ---- 一次更新對偶變數 (SciPy 的作法)：樹上的行 v -= minVal - spc，其列 u += minVal - spc ----
        #pragma unroll
        for (int c = 0; c < CPT; ++c) {
            const int j = tid + c * T;
            if (j < m && used[c]) {
                const REAL d = minVal - spc[c];
                v[c] -= d;
                const int pj = p[j];
                if (pj >= 0) u[pj] += d;
            }
        }
        if (tid == 0) u[i] += minVal;
        __syncthreads();                                  // way[]、u[] 寫完；p[] 讀完

        // ---- 沿 way 回溯增廣路徑 ----
        if (tid == 0) {
            int j = j0;
            while (j >= 0) {
                const int jp = way[j];
                p[j] = (jp < 0) ? i : p[jp];
                j = jp;
            }
        }
        __syncthreads();
    }

    if (STEPS != nullptr && tid == 0) STEPS[blockIdx.x] = nsteps;
    int* out = OUT + (size_t)blockIdx.x * n;
    for (int j = tid; j < m; j += T)
        if (p[j] >= 0) out[p[j]] = j;
}
"""

_cache = {}


def _kernel(real, cpt, pack):
    key = (real, cpt, pack)
    if key not in _cache:
        src = (_SRC.replace("__REAL__", real).replace("__CPT__", str(cpt))
               .replace("__PACK__", "1" if pack else "0")
               .replace("__ISFLOAT__", "1" if real == "float" else "0"))
        _cache[key] = cp.RawKernel(src, "hungarian_v4", options=("--use_fast_math",) if real == "float" else ())
    return _cache[key]


def shared_bytes(n, m, itemsize):
    return n * itemsize + 2 * m * 4 + 64 * itemsize + 64 * 4 + 16


def auto_threads(B, n, m):
    """
    每個矩陣的 thread 數 (RTX 3050 Ti Laptop、512x512 實測，見 scripts/hungarian_v4_bench.py --threads-sweep)：
      每個 SM 平均不到約 1.5 個矩陣 -> 256 (GPU 很空，縮短單一矩陣的時間比較重要)
      其他                          -> 128
    """
    n_sm = cp.cuda.Device().attributes["MultiProcessorCount"]
    t = 256 if B <= 1.5 * n_sm else 128
    return max(32, min(t, 32 * ((m + 31) // 32)))


def _as_cupy(x):
    if isinstance(x, cp.ndarray):
        return x
    if hasattr(x, "__dlpack__"):
        return cp.from_dlpack(x)
    return cp.asarray(x)


def row_order(c):
    """
    列的處理順序：每列最小成本「大」的先處理 (最大化機率時 = 最大機率最小、最難決定的列先配)。
    在很平的機率矩陣上 (每列最大機率只比 1/n 大一點) 實測 Dijkstra 步數少約 10% 到 20%。不影響結果的最佳性。
    """
    return cp.argsort(-c.min(axis=2), axis=1).astype(cp.int32)


def solve(cost, threads=None, dtype=None, out=None, steps=None, order=None):
    """
    cost : (B, n, m)，n <= m，最小化。cupy 陣列、torch CUDA 張量或 numpy。
    threads : 每個矩陣的 thread 數 (32 的倍數)；None = auto_threads
    dtype : None = 沿用 cost 的精度 (float32 或 float64)
    out : 可選 (B, n) int32 cupy 輸出陣列
    steps : 可選 (B,) uint64 cupy 陣列，回傳每個矩陣的 Dijkstra 步數
    order : None = 原順序 0..n-1 (預設)；"auto" = row_order；或 (B, n) int32 cupy 陣列
            float32 時 "auto" 雖然步數少約 15%，但捨入誤差會累積得比較多 (實測 512 個很平的 P 中只有 16 個
            剛好最佳，最大差 2.8e-7；原順序 322 個剛好最佳，最大差 2.8e-8)，所以只建議在 float64 使用。
    在目前的 cupy stream 上執行 (非同步)，回傳 (B, n) cupy int32。
    """
    c = _as_cupy(cost)
    if dtype is not None:
        c = c.astype(dtype, copy=False)
    if c.dtype not in (cp.float32, cp.float64):
        c = c.astype(cp.float32)
    c = cp.ascontiguousarray(c)
    B, n, m = c.shape
    assert n <= m, "需要 n <= m"
    if out is None:
        out = cp.empty((B, n), cp.int32)
    if B == 0:
        return out
    T = threads or auto_threads(B, n, m)
    assert T % 32 == 0 and 32 <= T <= 1024
    real = "float" if c.dtype == cp.float32 else "double"
    cpt = (m + T - 1) // T
    pack = m <= 32767
    if isinstance(order, str):
        assert order == "auto"
        order = row_order(c)
    if order is not None:
        order = cp.ascontiguousarray(order, dtype=cp.int32)
        assert order.shape == (B, n)
    k = _kernel(real, cpt, pack)
    k((B,), (T,), (c, np.int32(n), np.int32(m), out, steps if steps is not None else np.uint64(0),
                   order if order is not None else np.uint64(0)),
      shared_mem=shared_bytes(n, m, c.dtype.itemsize))
    return out


if __name__ == "__main__":
    from scipy.optimize import linear_sum_assignment
    rng = np.random.default_rng(0)
    cases = [("隨機 3x5x5", rng.random((3, 5, 5))),
             ("隨機 4x50x80 (長方形)", rng.random((4, 50, 80))),
             ("隨機 8x512x512", rng.random((8, 512, 512))),
             ("有負值 4x200x200", rng.standard_normal((4, 200, 200))),
             ("整數 0..9 4x512x512 (大量同分)", rng.integers(0, 10, (4, 512, 512)).astype(float)),
             ("整數 0..2 3x300x700 (長方形+同分)", rng.integers(0, 3, (3, 300, 700)).astype(float)),
             ("全部相同 2x256x256", np.ones((2, 256, 256)))]
    all_ok = True
    for name, c in cases:
        ok_case = True
        for dt in (cp.float32, cp.float64):
            for T in (32, 64, 128, 256):
                a = cp.asnumpy(solve(cp.asarray(c, dtype=dt), threads=T, order=("auto" if T != 64 else None)))
                r = np.arange(c.shape[1])
                ok = all(len(np.unique(a[b])) == c.shape[1] and
                         np.isclose(c[b][r, a[b]].sum(), c[b][linear_sum_assignment(c[b])].sum(), atol=1e-4)
                         for b in range(c.shape[0]))
                ok_case &= ok
                if not ok:
                    print("MISMATCH", name, np.dtype(dt).name, T)
        all_ok &= ok_case
        print(f"{name:<34} {'OK' if ok_case else '有錯誤'}")
    print("全部通過" if all_ok else "有錯誤!")
