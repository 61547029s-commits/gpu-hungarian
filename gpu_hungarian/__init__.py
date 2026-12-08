"""GPU 批次匈牙利演算法 (Hungarian / Kuhn-Munkres)。

    from gpu_hungarian import solve_batch, solve
    assign = solve_batch(cost)          # cost: (B, n, m) numpy，n <= m，最小化 -> (B, n) numpy；GPU + CPU 混合
    assign = solve(cost_gpu)            # 直接呼叫 v4 kernel：cupy / torch CUDA 輸入，回傳 cupy (B, n)
"""
from .hungarian_parallel import solve_batch
from .hungarian_batch_v4 import solve

__all__ = ["solve_batch", "solve"]
