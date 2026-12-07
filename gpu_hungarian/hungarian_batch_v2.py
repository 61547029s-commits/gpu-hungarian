"""
GPU 批次 Hungarian v2 (最佳化版)

和 v1 (gpu_batch_blocks.py) 一樣：一個 CUDA block 解一個矩陣，B 個矩陣同時在 GPU 上算。
最佳化：
  1. 每個 thread 負責固定幾個「行」(column)，該行的 v、minv、used 放在暫存器 (register)，
     不再存取 global memory；只有 p、way、u 放在 shared memory。
  2. 找最小值改用 warp shuffle (__shfl_down_sync)，每一步只需 4 次 __syncthreads (v1 約 13 次)。
  3. 可選 float32 (GeForce 顯卡的 float64 速度只有 float32 的 1/64)。

用法：
    from gpu_hungarian.hungarian_batch_v2 import hungarian_batch_v2
    assign = hungarian_batch_v2(cost)       # cost: (B, n, m) cupy/numpy，n <= m，最小化
                                            # assign[b, i] = 第 b 個矩陣中第 i 列分配到的行
"""
import numpy as np
import cupy as cp

_SRC = r"""
#define REAL __REAL__
#define CPT  __CPT__
#define INF_R ((REAL)1e30)

__device__ __forceinline__ void argmin_pair(REAL &v, int &j, REAL ov, int oj) {
    if (oj >= 0 && (j < 0 || ov < v || (ov == v && oj < j))) { v = ov; j = oj; }
}

extern "C" __global__
void hungarian_v2(const REAL* __restrict__ A, int n, int m, int* __restrict__ OUT)
{
    extern __shared__ unsigned char smem[];
    const int T = blockDim.x;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, nwarps = T >> 5;
    REAL* u      = (REAL*)smem;                       // [n]   列的位勢
    int*  p      = (int*)(u + n);                     // [m]   行 j 分配給哪一列 (-1 = 無)
    int*  way    = p + m;                             // [m]   增廣路徑上的前一行 (-1 = 根)
    REAL* red_v  = (REAL*)(way + m);                  // [32]  warp 歸約暫存
    int*  red_j  = (int*)(red_v + 32);                // [32]
    __shared__ int s_i0, s_j0, s_j1, s_done;
    __shared__ REAL s_delta;

    const REAL* a = A + (size_t)blockIdx.x * n * m;

    // 每個 thread 負責的行：j = tid + c*T (讀取同一列時合併存取)
    REAL v[CPT], minv[CPT];
    bool used[CPT];
    #pragma unroll
    for (int c = 0; c < CPT; ++c) v[c] = 0;
    for (int j = tid; j < m; j += T) p[j] = -1;
    for (int i = tid; i < n; i += T) u[i] = 0;
    __syncthreads();

    for (int i = 0; i < n; ++i) {
        #pragma unroll
        for (int c = 0; c < CPT; ++c) { minv[c] = INF_R; used[c] = false; }
        if (tid == 0) { s_i0 = i; s_j0 = -1; }
        __syncthreads();

        while (true) {
            const int i0 = s_i0, j0 = s_j0;
            const REAL ui0 = u[i0];
            const REAL* row = a + (size_t)i0 * m;

            // (1) 更新 minv 並找本 thread 的最小值
            REAL best = INF_R; int bestj = -1;
            #pragma unroll
            for (int c = 0; c < CPT; ++c) {
                const int j = tid + c * T;
                if (j < m && !used[c]) {
                    REAL cur = row[j] - ui0 - v[c];
                    if (cur < minv[c]) { minv[c] = cur; way[j] = j0; }
                    argmin_pair(best, bestj, minv[c], j);
                }
            }
            // (2) warp 內歸約，再跨 warp 歸約
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                REAL ov = __shfl_down_sync(0xffffffff, best, off);
                int  oj = __shfl_down_sync(0xffffffff, bestj, off);
                argmin_pair(best, bestj, ov, oj);
            }
            if (lane == 0) { red_v[warp] = best; red_j[warp] = bestj; }
            __syncthreads();
            if (warp == 0) {
                best = (lane < nwarps) ? red_v[lane] : INF_R;
                bestj = (lane < nwarps) ? red_j[lane] : -1;
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    REAL ov = __shfl_down_sync(0xffffffff, best, off);
                    int  oj = __shfl_down_sync(0xffffffff, bestj, off);
                    argmin_pair(best, bestj, ov, oj);
                }
                if (lane == 0) { s_delta = best; s_j1 = bestj; u[i] += best; }   // 根列 i 的位勢
            }
            __syncthreads();
            const REAL delta = s_delta;
            const int j1 = s_j1;

            // (3) 更新對偶變數：已使用的行 v -= delta、其列 u += delta；未使用的行 minv -= delta
            #pragma unroll
            for (int c = 0; c < CPT; ++c) {
                const int j = tid + c * T;
                if (j < m) {
                    if (used[c]) { v[c] -= delta; u[p[j]] += delta; }
                    else         { minv[c] -= delta; }
                }
            }
            __syncthreads();
            // (4) 判斷是否找到未分配的行；否則把 j1 加入樹
            if (tid == 0) {
                const int pj = p[j1];
                s_done = (pj < 0);
                s_j0 = j1;
                if (pj >= 0) s_i0 = pj;
            }
            #pragma unroll
            for (int c = 0; c < CPT; ++c)
                if (tid + c * T == j1) used[c] = true;      // 若結束則下一列會重設，不影響
            __syncthreads();
            if (s_done) break;
        }

        // (5) 沿 way 回溯增廣路徑
        if (tid == 0) {
            int j = s_j0;
            while (j >= 0) {
                const int jp = way[j];
                p[j] = (jp < 0) ? i : p[jp];
                j = jp;
            }
        }
        __syncthreads();
    }

    // 輸出：OUT[b, row] = col
    int* out = OUT + (size_t)blockIdx.x * n;
    for (int j = tid; j < m; j += T)
        if (p[j] >= 0) out[p[j]] = j;
}
"""

_cache = {}


def _kernel(real, cpt):
    key = (real, cpt)
    if key not in _cache:
        src = _SRC.replace("__REAL__", real).replace("__CPT__", str(cpt))
        _cache[key] = cp.RawKernel(src, "hungarian_v2", options=("--use_fast_math",) if real == "float" else ())
    return _cache[key]


def hungarian_batch_v2(cost, dtype=cp.float32, threads=256):
    """cost: (B, n, m)，n <= m，最小化。回傳 (B, n) cupy int32：列 -> 行。"""
    cost = cp.ascontiguousarray(cp.asarray(cost, dtype=dtype))
    B, n, m = cost.shape
    assert n <= m, "需要 n <= m"
    assert threads % 32 == 0 and threads <= 1024
    real = "float" if cost.dtype == cp.float32 else "double"
    cpt = (m + threads - 1) // threads
    rsize = cost.dtype.itemsize
    shmem = n * rsize + 2 * m * 4 + 32 * rsize + 32 * 4 + 16
    out = cp.empty((B, n), cp.int32)
    _kernel(real, cpt)((B,), (threads,), (cost, np.int32(n), np.int32(m), out), shared_mem=shmem)
    return out


if __name__ == "__main__":
    # 快速正確性測試
    from scipy.optimize import linear_sum_assignment
    rng = np.random.default_rng(0)
    for shape in [(3, 5, 5), (4, 50, 80), (8, 512, 512)]:
        c = rng.random(shape)
        for dt in (cp.float64, cp.float32):
            a = cp.asnumpy(hungarian_batch_v2(c, dtype=dt))
            ok = all(np.isclose(c[b][np.arange(shape[1]), a[b]].sum(),
                                c[b][linear_sum_assignment(c[b])].sum(), atol=1e-4) for b in range(shape[0]))
            print(shape, np.dtype(dt).name, "OK" if ok else "MISMATCH")
