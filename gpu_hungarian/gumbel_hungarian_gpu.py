"""
Gumbel-Sinkhorn + Hungarian (GPU 版，使用 CuPy)

依照參考程式改寫：
  - gumbel_sinkhorn：全部在 GPU 上算 (Gumbel 噪聲、logsumexp 正規化)
  - hungarian：矩陣運算 (列/行化簡、未覆蓋格減 k、重覆蓋格加 k) 在 GPU 上算；
    min_line_cover / independent_zeros 需要做二分圖最大匹配 (König 定理)，
    這是序列式的圖演算法，只把 n×n 的布林「零值遮罩」搬回 CPU 處理。
"""
import numpy as np
import cupy as cp


# ---------- GPU 版 logsumexp ----------
def logsumexp_gpu(X, axis):
    m = X.max(axis=axis, keepdims=True)
    return m + cp.log(cp.exp(X - m).sum(axis=axis, keepdims=True))


# ---------- Gumbel-Sinkhorn (GPU) ----------
def gumbel_sinkhorn(C, tau=1.0, n_iters=8):
    X = -C                                            # cost -> score
    U = cp.random.rand(*C.shape)                      # U ~ Uniform(0,1)
    U = cp.clip(U, 1e-20, 1 - 1e-12)                  # 避免 log(0)
    G = -cp.log(-cp.log(U))                           # Gumbel(0,1) 噪聲
    X = (X + G) / tau                                 # 擾動 + 溫度
    for _ in range(n_iters):
        X = X - logsumexp_gpu(X, axis=1)              # 每列和為 1
        X = X - logsumexp_gpu(X, axis=0)              # 每行和為 1
    return cp.exp(X)                                  # 軟排列矩陣


# ---------- 輔助：零值二分圖的最大匹配 (CPU, Kuhn 演算法) ----------
def _max_matching(Z):
    """Z: numpy bool (n×n)，Z[i,j]=True 代表 (i,j) 是零。回傳 match_row[i] = j 或 -1。"""
    n_r, n_c = Z.shape
    adj = [np.flatnonzero(Z[i]) for i in range(n_r)]
    match_col = -np.ones(n_c, dtype=int)

    def try_row(i, seen):
        for j in adj[i]:
            if not seen[j]:
                seen[j] = True
                if match_col[j] == -1 or try_row(match_col[j], seen):
                    match_col[j] = i
                    return True
        return False

    for i in range(n_r):
        try_row(i, np.zeros(n_c, dtype=bool))
    match_row = -np.ones(n_r, dtype=int)
    for j, i in enumerate(match_col):
        if i != -1:
            match_row[i] = j
    return match_row, match_col


def min_line_cover(Z_gpu):
    """König 定理：由最大匹配求最少覆蓋線。回傳 (rows, cols) 為 GPU bool 陣列。"""
    Z = cp.asnumpy(Z_gpu)
    match_row, match_col = _max_matching(Z)
    n_r, n_c = Z.shape
    vis_r = np.zeros(n_r, bool)
    vis_c = np.zeros(n_c, bool)
    stack = list(np.flatnonzero(match_row == -1))     # 從未匹配的列出發
    for i in stack:
        vis_r[i] = True
    while stack:                                      # 交錯路徑 BFS/DFS
        i = stack.pop()
        for j in np.flatnonzero(Z[i]):
            if not vis_c[j]:
                vis_c[j] = True
                i2 = match_col[j]
                if i2 != -1 and not vis_r[i2]:
                    vis_r[i2] = True
                    stack.append(i2)
    rows = ~vis_r                                     # 覆蓋：未拜訪的列 + 拜訪過的行
    cols = vis_c
    return cp.asarray(rows), cp.asarray(cols)


def independent_zeros(C_gpu):
    """每列每行各挑一個 0，回傳 assignment[i] = 列 i 分配到的行。"""
    match_row, _ = _max_matching(cp.asnumpy(C_gpu == 0))
    assert (match_row >= 0).all(), "找不到完整的獨立零集合"
    return match_row


# ---------- Hungarian (矩陣運算在 GPU) ----------
def hungarian(C, eps=1e-9):
    C = C.copy()
    n = C.shape[0]
    C -= C.min(axis=1, keepdims=True)                 # 列化簡
    C -= C.min(axis=0, keepdims=True)                 # 行化簡
    C[cp.abs(C) < eps] = 0                            # 浮點誤差清零
    while True:
        rows, cols = min_line_cover(C == 0)           # König 定理
        if int(rows.sum() + cols.sum()) == n:
            break                                     # n 條線 -> 最佳解
        mask_unc = (~rows)[:, None] & (~cols)[None, :]   # 未覆蓋格
        mask_dbl = rows[:, None] & cols[None, :]         # 重覆蓋格
        k = C[mask_unc].min()                         # 最小未覆蓋值
        C = C - k * mask_unc + k * mask_dbl
        C[cp.abs(C) < eps] = 0
    return independent_zeros(C)


# ---------- 執行 ----------
if __name__ == "__main__":
    print("GPU:", cp.cuda.runtime.getDeviceProperties(0)["name"].decode())

    C_cpu = np.array([[10, 19, 8, 15, 19],
                      [10, 18, 7, 17, 19],
                      [13, 16, 9, 14, 19],
                      [12, 19, 8, 18, 19],
                      [14, 17, 10, 19, 19]], dtype=float)
    C = cp.asarray(C_cpu)                             # 搬到 GPU
    n = C.shape[0]

    cp.random.seed(0)
    P = gumbel_sinkhorn(C, tau=1, n_iters=8)
    assignment = hungarian(1 - P)                     # 將軟排列硬化
    cost = float(C[cp.arange(n), cp.asarray(assignment)].sum())

    print("P (soft permutation, on", type(P).__module__, "):")
    print(np.round(cp.asnumpy(P), 3))
    print("assignment:", assignment)
    print("cost:", cost)

    # 驗證：Hungarian 直接作用在 C 上，應等於 SciPy 的最佳解
    from scipy.optimize import linear_sum_assignment
    a_opt = hungarian(C)
    r, c = linear_sum_assignment(C_cpu)
    print("hungarian(C) 直接求最佳:", a_opt, "cost =", C_cpu[range(n), a_opt].sum(),
          "| SciPy 最佳 cost =", C_cpu[r, c].sum())
