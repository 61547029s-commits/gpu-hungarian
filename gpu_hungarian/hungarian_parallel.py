"""
平行求解大量指派問題 (例如上千個 512x512 矩陣)

    from gpu_hungarian.hungarian_parallel import solve_batch
    assign = solve_batch(cost)                 # cost: (B, n, m) numpy，最小化；回傳 (B, n) 列 -> 行
    assign = solve_batch(-P)                   # P 是機率矩陣時：最大化總機率 (用 -P，不要用 1-P，見 README)

mode：
  "hybrid" (預設) : GPU (v4 kernel) 和 CPU 多執行緒同時算，GPU 分 gpu_fraction 比例的 block
  "gpu"           : 只用 GPU
  "cpu"           : 只用 CPU 多執行緒 (SciPy)
  "seq"           : 序列 (對照用)
"""
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.optimize import linear_sum_assignment

# hybrid 模式 GPU 分到的比例。RTX 3050 Ti Laptop + i7-14700、1024 個 512x512 (numpy 輸入，含傳輸) 實測：
#   容易的隨機矩陣最佳約 0.5 (但只用 CPU 更快)、很平的難解矩陣最佳約 0.8；0.7 是兩者的折衷
#   資料本來就在 GPU 上時，直接用 hungarian_batch_v4.solve 會快很多 (不必傳輸)
GPU_FRACTION = 0.7


def _cpu_solve(cost, workers):
    if len(cost) == 0:
        return np.empty((0, cost.shape[1]), np.int32)
    with ThreadPoolExecutor(workers) as ex:
        return np.stack(list(ex.map(lambda c: linear_sum_assignment(c)[1], cost))).astype(np.int32)


def solve_batch(cost, mode="hybrid", gpu_fraction=GPU_FRACTION,
                workers=None, gpu_chunk=1024, threads=None):
    """threads：GPU 每個矩陣的 thread 數，None = hungarian_batch_v4.auto_threads"""
    cost = np.asarray(cost)
    B = len(cost)
    workers = workers or os.cpu_count()
    if mode == "seq":
        return np.stack([linear_sum_assignment(c)[1] for c in cost]).astype(np.int32)
    if mode == "cpu":
        return _cpu_solve(cost, workers)

    import cupy as cp
    from .hungarian_batch_v4 import solve
    n_gpu = B if mode == "gpu" else int(round(B * gpu_fraction))

    # 1) 先把 GPU 的部分全部送出 (kernel 是非同步的，送出後 CPU 立刻可以做別的事)
    gpu_out = []
    for i in range(0, n_gpu, gpu_chunk):
        gpu_out.append(solve(cp.asarray(cost[i:min(i + gpu_chunk, n_gpu)], dtype=cp.float32), threads=threads))
    # 2) 同時 CPU 多執行緒處理剩下的 block
    cpu_part = _cpu_solve(cost[n_gpu:], workers)
    # 3) 等 GPU 算完，合併
    gpu_part = np.concatenate([cp.asnumpy(o) for o in gpu_out]) if gpu_out else np.empty((0, cost.shape[1]), np.int32)
    return np.concatenate([gpu_part, cpu_part])
