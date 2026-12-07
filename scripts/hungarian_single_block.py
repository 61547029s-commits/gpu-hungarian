"""
少量 block 版本：解 1 個 (預設) 或少量幾個指派問題 (預設 512x512)，並驗證 GPU 結果是否正確

驗證方式 (每個 block 都檢查)：
  1. 合法性：GPU 的配對是否每一列都分到不同的行 (沒有重複)
  2. 最佳性：GPU 的總成本/總機率 是否等於「直接算」的結果
       - CPU SciPy linear_sum_assignment (公認正確的標準實作)
       - n <= 8 時再加上暴力法 (列舉所有排列，絕對正確)
  同分 (tie) 時最佳配對不只一種，所以 GPU 和 CPU 的配對可能有幾列不同，
  只要總和相同就是正確的。

執行：
  python -W ignore scripts/hungarian_single_block.py                     # 1 個隨機 512x512 block
  python -W ignore scripts/hungarian_single_block.py --blocks 20         # 一次 20 個 block
  python -W ignore scripts/hungarian_single_block.py --n 5 --blocks 10   # 5x5，會加上暴力法驗證
  python -W ignore scripts/hungarian_single_block.py --dtype float64     # GPU 用 double 精度
  python -W ignore scripts/hungarian_single_block.py --input P.npy       # 讀自己的矩陣
      P.npy 可以是 (n, m) 單一矩陣或 (B, n, m) 多個矩陣
  加上 --maximize 表示輸入是機率矩陣 P (要最大化總機率)；否則視為成本矩陣 (最小化)

在程式中使用：
  from hungarian_single_block import solve_one, solve_many, verify
  assign = solve_one(cost)        # cost: (n, m)      -> (n,)    第 i 列分配到的行
  assign = solve_many(costs)      # costs: (B, n, m)  -> (B, n)  一次送進 GPU 同時算
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # 讓 scripts/ 能 import gpu_hungarian

import argparse
import itertools
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import logsumexp


def solve_many(costs, method="gpu", dtype="float32"):
    """
    解 B 個指派問題 (最小化)，costs: (B, n, m)，n <= m。
    method: "gpu"        -> hungarian_batch_v2，B 個矩陣一次送進 GPU 同時算
            "scipy"      -> SciPy 一個接一個 (CPU 序列，直接算)
            "scipy-mt"   -> SciPy + 多執行緒 (CPU 平行)
    """
    costs = np.asarray(costs)
    if method == "scipy":
        return np.stack([linear_sum_assignment(c)[1] for c in costs]).astype(np.int32)
    if method == "scipy-mt":
        with ThreadPoolExecutor() as ex:
            return np.stack(list(ex.map(lambda c: linear_sum_assignment(c)[1], costs))).astype(np.int32)
    import cupy as cp
    from gpu_hungarian.hungarian_batch_v2 import hungarian_batch_v2
    dt = cp.float64 if dtype == "float64" else cp.float32
    return cp.asnumpy(hungarian_batch_v2(cp.asarray(costs), dtype=dt, threads=128))


def solve_one(cost, method="gpu", dtype="float32"):
    """解單一個指派問題 (最小化)，cost: (n, m)。"""
    if method == "scipy-mt":
        method = "scipy"
    return solve_many(np.asarray(cost)[None], method, dtype)[0]


def brute_force(c):
    """暴力法：列舉所有可能的配對，回傳最小總成本 (只適合 n <= 8)。"""
    n, m = c.shape
    return min(sum(c[i, cols[i]] for i in range(n)) for cols in itertools.permutations(range(m), n))


def verify(cost, a_gpu, a_cpu, values=None, atol=None):
    """
    逐 block 比較 GPU 和 CPU (直接算) 的結果。
    cost   : (B, n, m) 成本矩陣 (最小化)
    values : 要顯示的矩陣 (例如機率 P)，預設就是 cost
    回傳 list[dict]，每個 block 一筆
    """
    values = cost if values is None else values
    B, n, m = cost.shape
    atol = atol if atol is not None else 1e-4 * max(1.0, float(np.abs(cost).max()))
    rows = np.arange(n)
    use_brute = n <= 8
    out = []
    for b in range(B):
        g, c = a_gpu[b], a_cpu[b]
        valid = len(np.unique(g)) == n and g.min() >= 0 and g.max() < m
        cost_g, cost_c = cost[b, rows, g].sum(), cost[b, rows, c].sum()
        diff = abs(cost_g - cost_c)
        ok = valid and diff <= atol
        r = dict(block=b, valid=valid,
                 val_gpu=values[b, rows, g].sum(), val_cpu=values[b, rows, c].sum(),
                 diff=diff, same_rows=int((g == c).sum()), ok=ok)
        if use_brute:
            best = brute_force(cost[b])
            r["brute_ok"] = abs(cost_g - best) <= atol and abs(cost_c - best) <= atol
            r["ok"] = ok and r["brute_ok"]
        out.append(r)
    return out


def sinkhorn_np(B, n, m, seed, scale=3.0, iters=20):
    """隨機分數經 Sinkhorn 正規化，得到 (近似) 雙隨機矩陣，(每列、每行和為 1)。"""
    s = np.random.default_rng(seed).standard_normal((B, n, m)) * scale
    for _ in range(iters):
        s = s - logsumexp(s, axis=2, keepdims=True)
        s = s - logsumexp(s, axis=1, keepdims=True)
    return np.exp(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=1, help="一次處理幾個 block")
    ap.add_argument("--n", type=int, default=512, help="矩陣大小 n x n (隨機產生時)")
    ap.add_argument("--input", default="", help="讀取 .npy 檔，(n, m) 或 (B, n, m)")
    ap.add_argument("--maximize", action="store_true", help="輸入是機率矩陣，要最大化總和")
    ap.add_argument("--dtype", choices=["float32", "float64"], default="float32", help="GPU 計算精度")
    ap.add_argument("--show", type=int, default=20, help="驗證表最多列出幾個 block")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # ---- 準備矩陣 ----
    if args.input:
        M = np.load(args.input).astype(np.float64)
        if M.ndim == 2:
            M = M[None]
        desc = f"檔案 {args.input}"
    else:
        M = sinkhorn_np(args.blocks, args.n, args.n, args.seed)
        args.maximize = True
        desc = "隨機的雙隨機矩陣 (Sinkhorn)"
    if M.shape[1] > M.shape[2]:
        sys.exit(f"列數 {M.shape[1]} 不可大於行數 {M.shape[2]}，請先轉置矩陣")
    cost = 1.0 - M if args.maximize else M
    B, n, m = cost.shape
    label = "總機率" if args.maximize else "總成本"
    print(f"矩陣：{desc}，{B} 個 block，每個 {n}x{m}，"
          f"{'最大化總機率' if args.maximize else '最小化總成本'}，GPU 精度 {args.dtype}")

    # ---- 預熱 GPU (第一次要編譯 kernel，不計時) ----
    solve_many(cost[:1], "gpu", args.dtype)

    # ---- 各方法計時 ----
    methods = ["scipy", "gpu"] if B == 1 else ["scipy", "scipy-mt", "gpu"]
    names = {"scipy": "CPU 直接算 (SciPy)", "scipy-mt": "CPU 多執行緒", "gpu": "GPU 批次"}
    res = {}
    for meth in methods:
        t = time.perf_counter()
        a = solve_many(cost, meth, args.dtype)
        res[meth] = (time.perf_counter() - t, a)

    base = res["scipy"][0]
    print(f"\n【執行時間】")
    print(f"{'方法':<18}{'總時間 (ms)':>12}{'每個 block (ms)':>16}{'加速':>8}")
    for meth, (dt, a) in res.items():
        print(f"{names[meth]:<18}{dt * 1000:>12.2f}{dt * 1000 / B:>16.2f}{base / dt:>7.1f}x")

    # ---- 驗證：GPU vs CPU 直接算 (以及小矩陣的暴力法) ----
    a_gpu, a_cpu = res["gpu"][1], res["scipy"][1]
    rep = verify(cost, a_gpu, a_cpu, values=M)
    brute = "brute_ok" in rep[0]
    print(f"\n【正確性驗證】GPU vs CPU 直接算" + ("，並用暴力法列舉所有排列確認" if brute else ""))
    hdr = f"{'block':>6}{'GPU ' + label:>16}{'CPU ' + label:>16}{'差異':>11}{'配對合法':>9}{'配對相同的列':>14}"
    print(hdr + (f"{'暴力法':>8}" if brute else "") + f"{'結果':>6}")
    for r in rep[:args.show]:
        line = (f"{r['block']:>6}{r['val_gpu']:>16.6f}{r['val_cpu']:>16.6f}{r['diff']:>11.1e}"
                f"{'是' if r['valid'] else '否':>9}{r['same_rows']:>10}/{n:<4}")
        if brute:
            line += f"{'一致' if r['brute_ok'] else '不一致':>7}"
        print(line + f"{'OK' if r['ok'] else '錯誤!':>6}")
    if B > args.show:
        print(f"{'...':>6}  (其餘 {B - args.show} 個 block 省略，用 --show 調整)")

    if "scipy-mt" in res:
        mt_ok = np.allclose(cost[np.arange(B)[:, None], np.arange(n), res["scipy-mt"][1]].sum(1),
                            cost[np.arange(B)[:, None], np.arange(n), a_cpu].sum(1), atol=1e-9)
        print(f"\nCPU 多執行緒 vs CPU 直接算：{'一致' if mt_ok else '不一致!'}")

    n_ok = sum(r["ok"] for r in rep)
    n_diff = sum(r["same_rows"] < n for r in rep)
    print(f"\n總結：{n_ok}/{B} 個 block 通過驗證", end="")
    print("，GPU 結果正確" if n_ok == B else "，有錯誤!")
    if n_diff:
        print(f"  註：有 {n_diff} 個 block 的配對和 CPU 不完全相同，但{label}相同，"
              f"代表有多組並列的最佳解 (同分)，都是正確答案。")

    # ---- 顯示部分結果 (第 0 個 block)，GPU 和 CPU 並排 ----
    show = min(n, 5)
    vlabel = "機率" if args.maximize else "成本"
    print(f"\n第 0 個 block 前 {show} 列的配對 (列 -> 行)：")
    print(f"{'列':>6}{'GPU':>8}{'CPU':>8}{vlabel:>10}")
    for i in range(show):
        g, c = a_gpu[0, i], a_cpu[0, i]
        print(f"{i:>6}{g:>8}{c:>8}{M[0, i, g]:>12.4f}" + ("" if g == c else "  (配對不同)"))

    sys.exit(0 if n_ok == B else 1)


if __name__ == "__main__":
    main()
