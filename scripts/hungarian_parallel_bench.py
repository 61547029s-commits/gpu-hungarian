"""
Hungarian 平行化效能比較：同時求解大量 512x512 指派問題

比較方法 (同一批矩陣、都求「總機率最大」的配對，並驗證結果一致)：
  1. CPU 序列   : SciPy linear_sum_assignment，一個 block 接一個
  2. CPU 多執行緒: SciPy + ThreadPoolExecutor
  3. CPU 多行程 : SciPy + ProcessPoolExecutor (每個 worker 一次處理一整段 block)
  4. GPU 批次   : CUDA kernel，一個 CUDA block 負責一個矩陣 (v1 gpu_batch_blocks.py、v2、v4)

矩陣來源：隨機分數經 Sinkhorn 正規化後的雙隨機矩陣

執行：
  python -W ignore scripts/hungarian_parallel_bench.py --blocks 1024
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # 讓 scripts/ 能 import gpu_hungarian

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np
from scipy.optimize import linear_sum_assignment


def _solve_one(cost):
    return linear_sum_assignment(cost)[1]          # 列 i -> 行


def _solve_chunk(costs):
    return np.stack([linear_sum_assignment(c)[1] for c in costs])


def make_matrices(B, seed, n=512):
    """回傳 P: (B, n, n) float64 numpy，隨機分數經 Sinkhorn 正規化後的雙隨機矩陣。"""
    import cupy as cp
    X = cp.random.RandomState(seed).standard_normal((B, n, n), dtype=cp.float32) * 3
    for _ in range(20):                                        # Sinkhorn (log 空間)
        for ax in (2, 1):
            m = X.max(axis=ax, keepdims=True)
            X = X - (m + cp.log(cp.exp(X - m).sum(axis=ax, keepdims=True)))
    return cp.asnumpy(cp.exp(X)).astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--procs", type=int, default=20)
    ap.add_argument("--gpu-batch", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--skip", default="", help="逗號分隔，可跳過：seq,thread,proc,gpu,gpu2,gpu4")
    args = ap.parse_args()
    skip = set(filter(None, args.skip.split(",")))

    print(f"產生 {args.blocks} 個 512x512 雙隨機矩陣 ...", flush=True)
    P = make_matrices(args.blocks, args.seed)
    cost = np.ascontiguousarray(1.0 - P)          # 最小化 (1-P) = 最大化總機率
    B = len(cost)
    obj = lambda asg: P[np.arange(B)[:, None], np.arange(512)[None, :], asg].sum(1)
    results = {}

    if "seq" not in skip:
        t = time.perf_counter()
        a = np.stack([_solve_one(c) for c in cost])
        results["CPU 序列 (SciPy)"] = (time.perf_counter() - t, a)

    if "thread" not in skip:
        t = time.perf_counter()
        with ThreadPoolExecutor(args.workers) as ex:
            a = np.stack(list(ex.map(_solve_one, cost)))
        results[f"CPU 多執行緒 x{args.workers}"] = (time.perf_counter() - t, a)

    if "proc" not in skip:
        chunks = np.array_split(cost, args.procs)
        with ProcessPoolExecutor(args.procs) as ex:
            list(ex.map(_solve_chunk, [c[:1] for c in chunks]))        # 先啟動 worker (不計時)
            t = time.perf_counter()
            a = np.concatenate(list(ex.map(_solve_chunk, chunks)))
            results[f"CPU 多行程 x{args.procs}"] = (time.perf_counter() - t, a)

    if "gpu" not in skip:
        import cupy as cp
        from gpu_hungarian.gpu_batch_blocks import hungarian_batch_gpu
        hungarian_batch_gpu(cp.asarray(cost[:2]))                      # 預熱
        cp.cuda.Device().synchronize()
        t = time.perf_counter()
        parts = []
        for i in range(0, B, args.gpu_batch):                          # 含 CPU->GPU 傳輸時間
            parts.append(cp.asnumpy(hungarian_batch_gpu(cp.asarray(cost[i:i + args.gpu_batch]))))
        a = np.concatenate(parts)
        results[f"GPU v1 (每批 {args.gpu_batch})"] = (time.perf_counter() - t, a)

    if "gpu2" not in skip:
        import cupy as cp
        from gpu_hungarian.hungarian_batch_v2 import hungarian_batch_v2
        for dt, th in [(cp.float64, 256), (cp.float32, 256), (cp.float32, 128), (cp.float32, 512)]:
            hungarian_batch_v2(cp.asarray(cost[:2]), dtype=dt, threads=th)     # 預熱/編譯
            cp.cuda.Device().synchronize()
            t = time.perf_counter()
            parts = []
            for i in range(0, B, args.gpu_batch):                              # 含 CPU->GPU 傳輸時間
                parts.append(cp.asnumpy(hungarian_batch_v2(cp.asarray(cost[i:i + args.gpu_batch]),
                                                           dtype=dt, threads=th)))
            a = np.concatenate(parts)
            results[f"GPU v2 {np.dtype(dt).name} t{th}"] = (time.perf_counter() - t, a)

    if "gpu4" not in skip:
        import cupy as cp
        from gpu_hungarian.hungarian_batch_v4 import solve as v4
        v4((cp.asarray(cost[:2]) - 1.0).astype(cp.float32))            # 預熱/編譯
        for name, dev_input in [("GPU v4 float32", False), ("GPU v4 float32 (資料已在 GPU)", True)]:
            Cg = cp.asarray(cost - 1.0, dtype=cp.float32) if dev_input else None    # 成本 -P (float64 算完才轉)
            cp.cuda.Device().synchronize()
            t = time.perf_counter()
            if dev_input:
                a = cp.asnumpy(v4(Cg))
            else:                                                      # 含 CPU->GPU 傳輸時間
                parts = []
                for i in range(0, B, args.gpu_batch):
                    g = cp.asarray(cost[i:i + args.gpu_batch])                 # 傳到 GPU 後再算 -P = (1-P) - 1
                    parts.append(cp.asnumpy(v4((g - 1.0).astype(cp.float32))))
                a = np.concatenate(parts)
            results[name] = (time.perf_counter() - t, a)
            del Cg

    ref = obj(_solve_chunk(cost[:0]) if False else next(iter(results.values()))[1])
    base = next(iter(results.values()))[0]
    print(f"\n{'方法':<30}{'時間 (s)':>10}{'blocks/s':>11}{'加速':>8}   正確性")
    for name, (dt, a) in results.items():
        perm_ok = all(np.array_equal(np.sort(r), np.arange(512)) for r in a)
        same = np.allclose(obj(a), ref, atol=1e-4)          # float32 允許極小的捨入差
        print(f"{name:<30}{dt:>10.3f}{B / dt:>11.1f}{base / dt:>7.1f}x   "
              f"{'OK' if perm_ok and same else '不一致!'}")


if __name__ == "__main__":
    main()
