"""GPU 批次匈牙利演算法 (Hungarian / Kuhn-Munkres)。

    from gpu_hungarian import solve_batch
    assign = solve_batch(cost)          # cost: (B, n, m)，n <= m，最小化 -> (B, n)
"""
from .hungarian_parallel import solve_batch

__all__ = ["solve_batch"]
