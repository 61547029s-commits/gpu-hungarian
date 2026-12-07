"""
GPU 版匈牙利演算法 (Hungarian / Kuhn-Munkres, O(n^3) shortest-augmenting-path 版本)

做法：整個演算法跑在「一個 CUDA kernel、一個 block」裡，
每一步「對所有欄 j 更新 minv、找最小值」由 1024 個 thread 平行處理 (shared-memory reduction)，
避免從 Python 反覆啟動 kernel 的開銷。

用法：
    from gpu_hungarian.hungarian_gpu import linear_sum_assignment_gpu
    row_ind, col_ind = linear_sum_assignment_gpu(cost)   # cost: numpy 或 cupy, shape (n, m), n <= m
"""
import numpy as np
import cupy as cp

_THREADS = 1024

_KERNEL_SRC = r"""
extern "C" __global__
void hungarian(const double* __restrict__ a, int n, int m,
               double* u, double* v, int* p, int* way,
               double* minv, unsigned char* used)
{
    // 陣列皆為 1-indexed：u[0..n], v/p/way/minv/used[0..m]
    const int tid = threadIdx.x;
    const int T = blockDim.x;
    const double INF = 1e300;

    __shared__ double s_val[1024];
    __shared__ int    s_idx[1024];
    __shared__ int    s_j0, s_i0, s_done;

    for (int i = 1; i <= n; ++i) {
        for (int j = tid; j <= m; j += T) { minv[j] = INF; used[j] = 0; }
        if (tid == 0) { p[0] = i; s_j0 = 0; }
        __syncthreads();

        while (true) {
            if (tid == 0) { used[s_j0] = 1; s_i0 = p[s_j0]; }
            __syncthreads();
            const int j0 = s_j0, i0 = s_i0;
            const double ui0 = u[i0];
            const double* row = a + (size_t)(i0 - 1) * m;

            // 1) 平行更新 minv，並找出未使用欄中的最小值 (delta, j1)
            double best = INF; int bestj = -1;
            for (int j = 1 + tid; j <= m; j += T) {
                if (!used[j]) {
                    double cur = row[j - 1] - ui0 - v[j];
                    if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
                    double mv = minv[j];
                    if (mv < best || (mv == best && j < bestj)) { best = mv; bestj = j; }
                }
            }
            s_val[tid] = best; s_idx[tid] = bestj;
            __syncthreads();
            for (int s = T >> 1; s > 0; s >>= 1) {
                if (tid < s) {
                    double ov = s_val[tid + s]; int oj = s_idx[tid + s];
                    if (oj != -1 && (s_idx[tid] == -1 || ov < s_val[tid] ||
                        (ov == s_val[tid] && oj < s_idx[tid]))) {
                        s_val[tid] = ov; s_idx[tid] = oj;
                    }
                }
                __syncthreads();
            }
            const double delta = s_val[0];
            const int j1 = s_idx[0];

            // 2) 平行更新對偶變數 u, v 與 minv
            for (int j = tid; j <= m; j += T) {
                if (used[j]) { u[p[j]] += delta; v[j] -= delta; }
                else         { minv[j] -= delta; }
            }
            __syncthreads();
            // 由 thread 0 決定是否結束，所有 thread 讀同一個 shared 值，
            // 避免 thread 0 先 break 並改寫 p[] 後，其他 thread 讀到不同結果而 deadlock
            if (tid == 0) { s_j0 = j1; s_done = (p[j1] == 0); }
            __syncthreads();
            if (s_done) break;
        }

        // 3) 沿 way 回溯增廣路徑 (序列步驟，由 thread 0 執行)
        if (tid == 0) {
            int j0 = s_j0;
            do { int j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0);
        }
        __syncthreads();
    }
}
"""

_kernel = cp.RawKernel(_KERNEL_SRC, "hungarian")


def linear_sum_assignment_gpu(cost):
    """回傳 (row_ind, col_ind)，與 scipy.optimize.linear_sum_assignment 相同格式（最小化）。"""
    cost = cp.asarray(cost, dtype=cp.float64)
    transposed = False
    if cost.shape[0] > cost.shape[1]:          # 演算法需要 n <= m
        cost = cost.T
        transposed = True
    cost = cp.ascontiguousarray(cost)
    n, m = cost.shape

    u = cp.zeros(n + 1, cp.float64)
    v = cp.zeros(m + 1, cp.float64)
    p = cp.zeros(m + 1, cp.int32)
    way = cp.zeros(m + 1, cp.int32)
    minv = cp.empty(m + 1, cp.float64)
    used = cp.empty(m + 1, cp.uint8)

    _kernel((1,), (_THREADS,), (cost, np.int32(n), np.int32(m), u, v, p, way, minv, used))

    p = cp.asnumpy(p)
    cols = np.nonzero(p[1:])[0]                # 被分配到的欄 (0-indexed)
    rows = p[1:][cols] - 1
    order = np.argsort(rows)
    rows, cols = rows[order], cols[order]
    if transposed:
        rows, cols = cols, rows
        order = np.argsort(rows)
        rows, cols = rows[order], cols[order]
    return rows, cols


if __name__ == "__main__":
    import time
    from scipy.optimize import linear_sum_assignment

    rng = np.random.default_rng(0)

    # 正確性測試：與 SciPy 比較總成本
    for shape in [(5, 5), (50, 80), (120, 60), (300, 300)]:
        c = rng.random(shape) * 100
        r, k = linear_sum_assignment_gpu(c)
        r2, k2 = linear_sum_assignment(c)
        ok = np.isclose(c[r, k].sum(), c[r2, k2].sum())
        print(f"{str(shape):>12}  GPU={c[r, k].sum():.4f}  SciPy={c[r2, k2].sum():.4f}  {'OK' if ok else 'MISMATCH'}")

    # 效能比較
    linear_sum_assignment_gpu(rng.random((10, 10)))   # 預熱 (第一次會編譯 kernel)
    for n in [1000, 2000, 4000]:
        c = rng.random((n, n))
        cg = cp.asarray(c)
        t = time.perf_counter(); linear_sum_assignment_gpu(cg); cp.cuda.Device().synchronize(); tg = time.perf_counter() - t
        t = time.perf_counter(); linear_sum_assignment(c); ts = time.perf_counter() - t
        print(f"n={n:5d}  GPU {tg:7.3f}s   SciPy(CPU) {ts:7.3f}s")
