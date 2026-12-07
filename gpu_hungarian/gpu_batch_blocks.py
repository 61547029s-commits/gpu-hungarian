"""
在 GPU 上「同時」計算多個 512×512 block 的 Gumbel-Sinkhorn + Hungarian

做法：
  1. Gumbel-Sinkhorn：把 B 個矩陣疊成 (B, n, n) 的 3D 陣列，一次在 GPU 上全部算完。
  2. Hungarian：一個 CUDA kernel，grid 有 B 個 block，
     「每個 CUDA block 負責一個矩陣」，B 個矩陣在 GPU 的各個 SM 上同時求解。
  3. 用 SciPy (CPU) 逐一驗證結果正確，並比較時間。

執行：
  python -W ignore gpu_hungarian/gpu_batch_blocks.py
  python -W ignore gpu_hungarian/gpu_batch_blocks.py --blocks 64 --n 512
"""
import argparse
import time

import numpy as np
import cupy as cp
from scipy.optimize import linear_sum_assignment


# =====================================================================
# 1) 批次 Gumbel-Sinkhorn (GPU)
# =====================================================================
def logsumexp_gpu(X, axis):
    m = X.max(axis=axis, keepdims=True)
    return m + cp.log(cp.exp(X - m).sum(axis=axis, keepdims=True))


def gumbel_sinkhorn_batch(C, tau=1.0, n_iters=8):
    """C: (B, n, n) 的 cupy 陣列，回傳 (B, n, n) 的軟排列矩陣 P。"""
    X = -C
    U = cp.random.rand(*C.shape, dtype=C.dtype)
    U = cp.clip(U, 1e-20, 1 - 1e-7)
    G = -cp.log(-cp.log(U))                    # Gumbel(0,1) 噪聲
    X = (X + G) / tau
    for _ in range(n_iters):
        X = X - logsumexp_gpu(X, axis=2)       # 每個矩陣的「列」和為 1
        X = X - logsumexp_gpu(X, axis=1)       # 每個矩陣的「行」和為 1
    return cp.exp(X)


# =====================================================================
# 2) 批次 Hungarian (GPU)：一個 CUDA block 解一個矩陣
# =====================================================================
_KERNEL_SRC = r"""
extern "C" __global__
void hungarian_batch(const double* __restrict__ A, int n, int m,
                     double* U, double* V, int* P, int* WAY,
                     double* MINV, unsigned char* USED)
{
    // blockIdx.x = 第幾個矩陣；每個矩陣有自己的一份工作陣列
    const int b = blockIdx.x;
    const double* a = A + (size_t)b * n * m;
    double* u = U + (size_t)b * (n + 1);
    double* v = V + (size_t)b * (m + 1);
    int* p = P + (size_t)b * (m + 1);
    int* way = WAY + (size_t)b * (m + 1);
    double* minv = MINV + (size_t)b * (m + 1);
    unsigned char* used = USED + (size_t)b * (m + 1);

    const int tid = threadIdx.x;
    const int T = blockDim.x;                  // 必須是 2 的次方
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

            // 平行更新 minv 並找最小值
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

            // 平行更新對偶變數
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

        // 回溯增廣路徑
        if (tid == 0) {
            int j0 = s_j0;
            do { int j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0);
        }
        __syncthreads();
    }
}
"""
_kernel = cp.RawKernel(_KERNEL_SRC, "hungarian_batch")


def hungarian_batch_gpu(cost, threads=512):
    """
    cost: (B, n, n) cupy 陣列 (最小化)。
    回傳 assignment: (B, n) cupy int 陣列，assignment[b, i] = 第 b 個矩陣中列 i 分配到的行。
    """
    cost = cp.ascontiguousarray(cost, dtype=cp.float64)
    B, n, m = cost.shape
    assert n == m, "此版本假設方陣"
    u = cp.zeros((B, n + 1), cp.float64)
    v = cp.zeros((B, m + 1), cp.float64)
    p = cp.zeros((B, m + 1), cp.int32)
    way = cp.zeros((B, m + 1), cp.int32)
    minv = cp.empty((B, m + 1), cp.float64)
    used = cp.empty((B, m + 1), cp.uint8)

    _kernel((B,), (threads,), (cost, np.int32(n), np.int32(m), u, v, p, way, minv, used))

    # p[b, j] = 分配到行 j 的列 (1-indexed) -> 轉成 assignment[b, 列] = 行
    rows = p[:, 1:] - 1                                    # (B, m)
    assignment = cp.empty((B, n), cp.int32)
    bidx = cp.repeat(cp.arange(B), m)
    assignment[bidx, rows.ravel()] = cp.tile(cp.arange(m, dtype=cp.int32), B)
    return assignment


# =====================================================================
# 3) 資料來源：之後換成你的真實資料，只要改這個函式
# =====================================================================
def get_blocks(start, count, n, seed):
    """
    回傳第 start ~ start+count-1 個 block，形狀 (count, n, n) 的 cupy float32 陣列。
    目前：0~100 的均勻亂數 (每批用不同 seed，結果可重現)。
    換成真實資料的例子：
        return cp.asarray(all_blocks_numpy[start:start + count], dtype=cp.float32)
    """
    rs = cp.random.RandomState(seed + start)
    return rs.rand(count, n, n, dtype=cp.float32) * 100


# =====================================================================
# 4) 自動決定每批大小
# =====================================================================
def auto_batch_size(n, safety=0.7):
    """依照目前 GPU 剩餘記憶體估算一批能放幾個 block。"""
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    free, total = cp.cuda.Device().mem_info
    # 實測 512×512 每個 block 尖峰約 12 MB，保守抓 16 MB，並依 n^2 縮放
    per_block = 16 * 1024**2 * (n / 512) ** 2
    return max(1, int(free * safety // per_block)), free, total


# =====================================================================
# 5) 單一批次的計算
# =====================================================================
def run_one_batch(C, tau, n_iters):
    """C: (b, n, n)。回傳 (assignment, costs, Q)，Q = 1 - P (給驗證用)。"""
    P = gumbel_sinkhorn_batch(C, tau=tau, n_iters=n_iters)
    Q = 1 - P.astype(cp.float64)
    del P
    assignment = hungarian_batch_gpu(Q)
    b, n, _ = C.shape
    costs = C[cp.arange(b)[:, None], cp.arange(n)[None, :], assignment].sum(axis=1)
    return assignment, costs, Q


# =====================================================================
# 6) 主程式
# =====================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=32, help="總 block 數量")
    ap.add_argument("--batch-size", type=int, default=0,
                    help="每批送進 GPU 的 block 數；0 = 依剩餘記憶體自動決定")
    ap.add_argument("--n", type=int, default=512, help="每個 block 的大小 n×n")
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-check", action="store_true", help="跳過 CPU 驗證")
    ap.add_argument("--save", type=str, default="", help="把結果存成 .npz 檔")
    args = ap.parse_args()
    total, n = args.blocks, args.n

    print(f"GPU: {cp.cuda.runtime.getDeviceProperties(0)['name'].decode()}")

    # ---- 預熱：第一次呼叫會編譯 kernel，不計時 ----
    run_one_batch(get_blocks(0, 1, 8, 0), args.tau, args.iters)
    cp.cuda.Device().synchronize()

    if args.batch_size > 0:
        bs = args.batch_size
        print(f"每批 {bs} 個 block (手動指定)")
    else:
        bs, free, tot = auto_batch_size(n)
        print(f"GPU 記憶體剩餘 {free / 1024**2:.0f} / {tot / 1024**2:.0f} MiB "
              f"-> 每批自動設為 {bs} 個 block")
    bs = min(bs, total)
    n_batches = (total + bs - 1) // bs
    print(f"總共 {total} 個 {n}×{n} 的 block，分 {n_batches} 批\n")

    # 結果存放在 CPU 記憶體 (不佔 GPU)
    all_assign = np.empty((total, n), dtype=np.int32)
    all_costs = np.empty(total, dtype=np.float64)
    n_ok = n_perm = 0
    gpu_time = cpu_time = 0.0
    pool = cp.get_default_memory_pool()

    for k in range(n_batches):
        start = k * bs
        cnt = min(bs, total - start)

        try:
            t0 = time.perf_counter()
            C = get_blocks(start, cnt, n, args.seed)
            assignment, costs, Q = run_one_batch(C, args.tau, args.iters)
            cp.cuda.Device().synchronize()
            dt = time.perf_counter() - t0
        except cp.cuda.memory.OutOfMemoryError:
            print(f"\n[錯誤] 第 {k + 1} 批 ({cnt} 個 block) 顯示記憶體不足，"
                  f"請用 --batch-size 設小一點 (例如 {max(1, bs // 2)})")
            return
        gpu_time += dt

        asg = cp.asnumpy(assignment)
        all_assign[start:start + cnt] = asg
        all_costs[start:start + cnt] = cp.asnumpy(costs)
        n_perm += sum(np.array_equal(np.sort(a), np.arange(n)) for a in asg)

        msg = (f"第 {k + 1:3d}/{n_batches} 批  block {start:5d}~{start + cnt - 1:5d}  "
               f"GPU {dt:6.3f} s  顯存使用 {pool.used_bytes() / 1024**2:6.0f} MiB")

        if not args.no_check:
            Qn = cp.asnumpy(Q)
            t1 = time.perf_counter()
            ok = 0
            for b in range(cnt):
                r, c = linear_sum_assignment(Qn[b])
                ok += np.isclose(Qn[b][np.arange(n), asg[b]].sum(), Qn[b][r, c].sum(),
                                 rtol=0, atol=1e-6)
            cpu_time += time.perf_counter() - t1
            n_ok += ok
            msg += f"  驗證 {ok}/{cnt}"
        print(msg)

        # 釋放這一批的 GPU 記憶體，讓下一批使用
        del C, assignment, costs, Q
        pool.free_all_blocks()

    print(f"\n[GPU] 總計算時間: {gpu_time:.3f} s  "
          f"({total / gpu_time:.1f} blocks/s)")
    print(f"每個結果都是合法排列: {n_perm}/{total}")
    if not args.no_check:
        print(f"與 SciPy 最佳解一致: {n_ok}/{total}  "
              f"(CPU SciPy 只算 Hungarian 就花 {cpu_time:.3f} s)")

    show = min(total, 5)
    print("\n前幾個 block 的 cost:", np.round(all_costs[:show], 3))

    if args.save:
        np.savez(args.save, assignment=all_assign, cost=all_costs)
        print(f"結果已存到 {args.save}  (assignment: {all_assign.shape}, cost: {all_costs.shape})")


if __name__ == "__main__":
    main()
