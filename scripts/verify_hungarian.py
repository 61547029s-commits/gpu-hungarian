"""
驗證 GPU Hungarian (hungarian_batch_v4 / hungarian_batch_v2 / solve_batch) 的正確性

檢查方式：
  1. 合法性：每一列都分到不同的行 (是一個合法的指派，沒有重複)
  2. 最佳性：總成本 = 標準答案的最小總成本
     - 小矩陣 (n <= 7)：暴力法列舉所有排列，得到「絕對正確」的答案
     - 大矩陣 (512x512)：和 SciPy linear_sum_assignment (公認正確的實作) 比較
  注意：同分 (tie) 時可能有好幾種配對都是最佳解，GPU 和 SciPy 選的配對可能不同，
        所以比較的是「總成本」，不是逐一比較配對。

執行：
  python -W ignore scripts/verify_hungarian.py
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # 讓 scripts/ 能 import gpu_hungarian

import itertools

import numpy as np
import cupy as cp
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp

from gpu_hungarian.hungarian_batch_v2 import hungarian_batch_v2
from gpu_hungarian.hungarian_batch_v4 import solve as v4
from gpu_hungarian.hungarian_parallel import solve_batch

rng = np.random.default_rng(0)
n_pass = n_fail = 0


def total(cost, assign):
    """每個矩陣的總成本，cost: (B, n, m)，assign: (B, n)"""
    B, n = assign.shape
    return cost[np.arange(B)[:, None], np.arange(n)[None, :], assign].sum(1)


def is_valid(assign, m):
    return all(len(np.unique(r)) == len(r) and r.min() >= 0 and r.max() < m for r in assign)


def brute_force(c):
    n, m = c.shape
    return min(sum(c[i, cols[i]] for i in range(n)) for cols in itertools.permutations(range(m), n))


def report(name, ok, extra=""):
    global n_pass, n_fail
    n_pass += ok
    n_fail += not ok
    print(f"  [{'通過' if ok else '失敗'}] {name} {extra}", flush=True)


def check(name, cost, ref, dtype, atol, solver="v2", **kw):
    if solver == "v2":
        a = cp.asnumpy(hungarian_batch_v2(cp.asarray(cost), dtype=dtype, threads=128))
    elif solver == "v4":
        a = cp.asnumpy(v4(cp.asarray(cost, dtype=dtype), **kw))
    else:
        a = solve_batch(cost, mode=solver)
    got = total(cost, a)
    err = np.abs(got - ref).max()
    report(name, is_valid(a, cost.shape[2]) and err <= atol, f"(最大誤差 {err:.2e})")


def sinkhorn(B, n, scale=3.0):
    """產生雙隨機矩陣 (Sinkhorn 正規化)"""
    s = rng.standard_normal((B, n, n)) * scale
    for _ in range(20):
        s = s - logsumexp(s, axis=2, keepdims=True)
        s = s - logsumexp(s, axis=1, keepdims=True)
    return np.exp(s)


# ---------------------------------------------------------------- 1. 暴力法
print("1. 小矩陣 vs 暴力法 (列舉所有排列，絕對正確的答案)")
for (n, m) in [(1, 1), (2, 2), (3, 3), (5, 5), (7, 7), (3, 5), (4, 7)]:
    for kind in ["實數", "整數 0~3 (大量同分)"]:
        B = 30
        cost = rng.random((B, n, m)) if kind == "實數" else rng.integers(0, 4, (B, n, m)).astype(float)
        ref = np.array([brute_force(c) for c in cost])
        for dt in (cp.float64, cp.float32):
            check(f"v2 {n}x{m} {kind:<16} {np.dtype(dt).name}", cost, ref, dt, 1e-5)
            check(f"v4 {n}x{m} {kind:<16} {np.dtype(dt).name}", cost, ref, dt, 1e-5, solver="v4", threads=32)

# ---------------------------------------------------------------- 2. SciPy
print("\n2. 512x512 vs SciPy")
B = 40
cases = {
    "隨機實數 0~1":          rng.random((B, 512, 512)),
    "隨機整數 0~100":        rng.integers(0, 101, (B, 512, 512)).astype(float),
    "整數 0~2 (大量同分)":   rng.integers(0, 3, (B, 512, 512)).astype(float),
    "含負數 -50~50":         rng.uniform(-50, 50, (B, 512, 512)),
    "機率矩陣 1-P (雙隨機)": 1.0 - sinkhorn(B, 512),
    "機率矩陣 -P (雙隨機)":  -sinkhorn(B, 512),
    "全部相同":              np.ones((B, 512, 512)),
}
for name, cost in cases.items():
    ref = np.array([c[np.arange(512), linear_sum_assignment(c)[1]].sum() for c in cost])
    atol32 = 1e-4 * max(1.0, np.abs(cost).max())
    check(f"v2 {name:<18} float64", cost, ref, cp.float64, 1e-6)
    check(f"v2 {name:<18} float32", cost, ref, cp.float32, atol32)
    check(f"v4 {name:<18} float64", cost, ref, cp.float64, 1e-6, solver="v4")
    check(f"v4 {name:<18} float64 列排序", cost, ref, cp.float64, 1e-6, solver="v4", order="auto")
    for T in (32, 128, 256):
        check(f"v4 {name:<18} float32 T={T}", cost, ref, cp.float32, atol32, solver="v4", threads=T)

# ---------------------------------------------------------------- 3. 長方形
print("\n3. 長方形 (列 < 行，例如 300x512) vs SciPy")
cost = rng.random((20, 300, 512))
ref = np.array([c[np.arange(300), linear_sum_assignment(c)[1]].sum() for c in cost])
check("v2 300x512 float32", cost, ref, cp.float32, 1e-4)
check("v4 300x512 float32", cost, ref, cp.float32, 1e-4, solver="v4")
check("v4 300x512 float64", cost, ref, cp.float64, 1e-6, solver="v4")

# ---------------------------------------------------------------- 4. 已知答案
print("\n4. 已知答案：把一個排列放在對角線上，答案一定是那個排列")
perm = np.stack([rng.permutation(512) for _ in range(10)])
cost = rng.uniform(1, 2, (10, 512, 512))
cost[np.arange(10)[:, None], np.arange(512)[None, :], perm] = 0.0      # 只有這些位置成本為 0
a = cp.asnumpy(hungarian_batch_v2(cp.asarray(cost), dtype=cp.float32, threads=128))
report("v2 找回隱藏的排列", np.array_equal(a, perm))
a = cp.asnumpy(v4(cp.asarray(cost, dtype=cp.float32)))
report("v4 找回隱藏的排列", np.array_equal(a, perm))

# ---------------------------------------------------------------- 5. 平行介面
print("\n5. hungarian_parallel.solve_batch 各模式 (機率矩陣 -P，300 個 block)")
P = sinkhorn(300, 512)
cost = -P
ref = np.array([c[np.arange(512), linear_sum_assignment(c)[1]].sum() for c in cost])
for mode in ["hybrid", "gpu", "cpu"]:
    check(f"mode={mode:<7}", cost, ref, None, 1e-4, solver=mode)

print(f"\n總結：{n_pass} 項通過，{n_fail} 項失敗")
