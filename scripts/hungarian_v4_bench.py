"""
v4 kernel 效能比較：CPU 多執行緒 (SciPy) vs GPU v2 vs GPU v4，並驗證每個結果都是最佳解

矩陣 (都在 GPU 上產生，float32，成本 = -P，最大化總機率)：
  --kind flat   : 秩 1 的分數 s_ij = scale * x_i * y_j 經 Sinkhorn。P 很平 (每列最大機率約 0.0025，均勻 = 1/512)，
                  而且列和列之間很像，增廣路徑很長 (每個 512x512 約 5 萬步)，是 GPU 每步延遲最吃重的情況。
                  (步數和每列最大機率都和 GS-3DNet 模型輸出的 P 很接近)
  --kind random : 獨立的常態分數 (標準差 --scale) 經 Sinkhorn，每個矩陣只要幾千步 (容易解)

時間：
  CPU 多執行緒 : P 先從 GPU 搬回 CPU (計入時間)，SciPy float64
  GPU         : 不含資料產生 (P 本來就在 GPU 上)，取 3 次中最快的一次

執行：
  python -W ignore scripts/hungarian_v4_bench.py
  python -W ignore scripts/hungarian_v4_bench.py --kind random --blocks 64 256 1024
  python -W ignore scripts/hungarian_v4_bench.py --threads-sweep
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # 讓 scripts/ 能 import gpu_hungarian

import argparse
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import cupy as cp
from scipy.optimize import linear_sum_assignment

from gpu_hungarian.hungarian_batch_v2 import hungarian_batch_v2
from gpu_hungarian.hungarian_batch_v4 import solve as v4, auto_threads


def _lse(x, axis):
    mx = x.max(axis=axis, keepdims=True)
    return mx + cp.log(cp.exp(x - mx).sum(axis=axis, keepdims=True))


def make_costs(B, n, kind, scale, seed, chunk=64):
    """回傳 (B, n, n) cupy float32 的 -P。"""
    rng = cp.random.default_rng(seed)
    out = cp.empty((B, n, n), cp.float32)
    for i in range(0, B, chunk):
        b = min(chunk, B - i)
        if kind == "flat":
            x = rng.standard_normal((b, n, 1), dtype=cp.float32)
            y = rng.standard_normal((b, 1, n), dtype=cp.float32)
            s = scale * x * y
        else:
            s = rng.standard_normal((b, n, n), dtype=cp.float32) * scale
        for _ in range(20):                                    # Sinkhorn (log 空間)
            s -= _lse(s, 2)
            s -= _lse(s, 1)
        out[i:i + b] = -cp.exp(s)
    return out


def cpu_mt(C, workers):
    t = time.perf_counter()
    cost = cp.asnumpy(C).astype(np.float64)
    n = cost.shape[1]
    out = np.empty((len(cost), n), np.int32)

    def one(b):
        out[b] = linear_sum_assignment(cost[b])[1]
    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, range(len(cost))))
    return time.perf_counter() - t, out


def gpu_time(f, repeat=3):
    best, res = 1e9, None
    for _ in range(repeat):
        cp.cuda.Device().synchronize()
        t = time.perf_counter()
        res = f()
        cp.cuda.Device().synchronize()
        best = min(best, time.perf_counter() - t)
    return best, cp.asnumpy(res)


def total_prob(C, a):
    B, n = a.shape
    ag = cp.asarray(a)
    return cp.asnumpy(-C[cp.arange(B)[:, None], cp.arange(n)[None, :], ag].astype(cp.float64).sum(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["flat", "random"], default="flat")
    ap.add_argument("--scale", type=float, default=None, help="分數的尺度 (預設 flat 0.3、random 3.0)")
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--blocks", type=int, nargs="+", default=[16, 64, 256, 1024])
    ap.add_argument("--threads-sweep", action="store_true", help="v4 每種 thread 數都測")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    scale = args.scale if args.scale is not None else (0.3 if args.kind == "flat" else 3.0)
    n = args.n

    dev = cp.cuda.Device()
    name = cp.cuda.runtime.getDeviceProperties(dev.id)["name"].decode()
    n_sm = dev.attributes["MultiProcessorCount"]
    C = make_costs(max(args.blocks), n, args.kind, scale, args.seed)
    rmax = float(cp.median(-C.min(axis=2)))
    print(f"GPU {name} ({n_sm} SM)，CPU 執行緒 {args.workers}")
    print(f"矩陣 {args.kind} (scale {scale})，{n}x{n}，每列最大機率 median {rmax:.4f} (均勻 = {1 / n:.4f})")

    tmax = 32 * ((n + 31) // 32)
    thr = tuple(T for T in (32, 64, 128, 256, 512) if T <= tmax) if args.threads_sweep else ()
    for T in (32, 64, 128, 256, 512):                          # 預熱 / 編譯
        if T <= tmax:
            v4(C[:2], threads=T)
    hungarian_batch_v2(C[:2], dtype=cp.float32, threads=128)
    hungarian_batch_v2(C[:2], dtype=cp.float32, threads=256)
    st = cp.zeros(min(64, len(C)), cp.uint64)
    v4(C[:len(st)], steps=st)
    steps = float(cp.asnumpy(st).mean())
    print(f"每個矩陣平均 Dijkstra 步數 {steps:,.0f} (每列 {steps / n:.1f} 步)")

    hdr = (f"\n{'B':>6}{'CPU-mt':>9}{'v2':>8}{'v4':>8}" + "".join(f"{'T=' + str(T):>8}" for T in thr)
           + f"{'v4/v2':>8}{'v4/CPU':>8}  最佳解 (和 SciPy 差 <= 1e-6)")
    print("時間 (ms)" + hdr)
    for B in args.blocks:
        sub = C[:B]
        tc, a_cpu = cpu_mt(sub, args.workers)
        p_ref = total_prob(sub, a_cpu)
        t2, _ = gpu_time(lambda: hungarian_batch_v2(sub, dtype=cp.float32, threads=256 if B <= 1.5 * n_sm else 128))
        t4, a4 = gpu_time(lambda: v4(sub))
        sweep = [gpu_time(lambda: v4(sub, threads=T))[0] for T in thr]
        gap = p_ref - total_prob(sub, a4)
        ok = int((np.abs(gap) <= 1e-6).sum())
        print(f"{B:>6}{tc * 1e3:>9.0f}{t2 * 1e3:>8.0f}{t4 * 1e3:>8.0f}" + "".join(f"{x * 1e3:>8.0f}" for x in sweep)
              + f"{t2 / t4:>7.2f}x{tc / t4:>7.1f}x  {ok}/{B} (最大差 {gap.max():.1e}，T={auto_threads(B, n, n)})",
              flush=True)


if __name__ == "__main__":
    main()
