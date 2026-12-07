"""
2048 x 2048 版本：用 GPU 批次解多個 2048x2048 指派問題，並和 CPU 直接算 (SciPy) 比較、驗證正確性

和 512x512 版本 (hungarian_single_block.py) 的差別：
  1. threads 預設 256 (每個執行緒負責 2048/256 = 8 行；128 會變成 16 行，暫存器負擔太重)
  2. 分批送進 GPU：每個 2048x2048 float32 矩陣 16 MB，依 GPU 剩餘記憶體自動決定每批幾個 block
  3. 先在 CPU 轉成 float32 再傳到 GPU (避免 GPU 上同時存在 float64 和 float32 兩份)
  4. 成本用 -P 而不是 1-P：P 的值平均只有 1/2048，1-P 在 float32 下會失去細節
  5. 測試矩陣一個 block 一個 block 產生，節省 CPU 記憶體
  kernel 本身 (hungarian_batch_v2.py) 不用改：2048 時每個矩陣的共享記憶體約 24 KB，
  沒有超過 48 KB 的預設上限。

執行：
  python -W ignore scripts/hungarian_2048.py                        # 4 個隨機 2048x2048 block
  python -W ignore scripts/hungarian_2048.py --blocks 20            # 20 個 block
  python -W ignore scripts/hungarian_2048.py --threads 512          # 換執行緒數量比較速度
  python -W ignore scripts/hungarian_2048.py --gpu-chunk 8          # 手動指定每批幾個 block
  python -W ignore scripts/hungarian_2048.py --dtype float64        # GPU 用 double 精度
  python -W ignore scripts/hungarian_2048.py --input P.npy --maximize   # 讀自己的矩陣
      P.npy 可以是 (n, m) 或 (B, n, m)；--maximize 表示輸入是機率矩陣 P (要最大化總機率)

在程式中使用：
  from hungarian_2048 import solve_gpu
  assign = solve_gpu(-P)          # P: (B, 2048, 2048) 機率矩陣 -> (B, 2048)，第 i 列分配到的行
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # 讓 scripts/ 能 import gpu_hungarian

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.optimize import linear_sum_assignment

from hungarian_single_block import verify

N_DEFAULT = 2048
THREADS_DEFAULT = 256


def auto_chunk(n, m, dtype="float32", safety=0.5):
    """依 GPU 目前剩餘記憶體，決定每批最多送幾個 block。"""
    import cupy as cp
    cp.get_default_memory_pool().free_all_blocks()
    free, _ = cp.cuda.runtime.memGetInfo()
    per_block = n * m * np.dtype(dtype).itemsize + n * 4          # 成本矩陣 + 輸出
    return max(1, int(free * safety // per_block))


def solve_gpu(cost, dtype="float32", threads=THREADS_DEFAULT, gpu_chunk=0, verbose=False):
    """
    GPU 解 B 個指派問題 (最小化)，cost: (B, n, m) numpy，n <= m。回傳 (B, n) int32。
    gpu_chunk = 0 表示自動依剩餘記憶體決定每批幾個 block。
    """
    import cupy as cp
    from gpu_hungarian.hungarian_batch_v2 import hungarian_batch_v2
    cost = np.asarray(cost)
    B, n, m = cost.shape
    np_dt = np.float64 if dtype == "float64" else np.float32
    chunk = gpu_chunk or auto_chunk(n, m, dtype)
    if verbose:
        print(f"GPU 每批 {chunk} 個 block (每個 {n * m * np.dtype(np_dt).itemsize / 2**20:.0f} MB)，"
              f"threads {threads}，共 {(B + chunk - 1) // chunk} 批")
    out = []
    for i in range(0, B, chunk):
        part = np.ascontiguousarray(cost[i:i + chunk], dtype=np_dt)          # 先在 CPU 轉精度
        g = cp.empty(part.shape, part.dtype)
        g.set(part)               # 直接複製到 GPU；cp.asarray 會先配置同樣大小的鎖定記憶體 (pinned)
                                  # 當暫存區，大批次時在 Windows 上會配置失敗
        a = hungarian_batch_v2(g, dtype=cp.dtype(np_dt), threads=threads)
        out.append(cp.asnumpy(a))
        del a, g
        cp.get_default_memory_pool().free_all_blocks()                      # 每批結束釋放 GPU 記憶體
    return np.concatenate(out)


def solve_cpu(cost, multithread=False):
    """CPU 直接算 (SciPy)。multithread=True 時用多執行緒同時算多個 block。"""
    f = lambda c: linear_sum_assignment(c)[1]
    if multithread:
        with ThreadPoolExecutor() as ex:
            return np.stack(list(ex.map(f, cost))).astype(np.int32)
    return np.stack([f(c) for c in cost]).astype(np.int32)


def make_random_P(B, n, seed, scale=3.0, iters=20):
    """產生 B 個 n x n 雙隨機矩陣 (Sinkhorn)，一個 block 一個 block 在 GPU 上做，節省記憶體。"""
    import cupy as cp

    def lse(x, axis):                                        # log-sum-exp (數值穩定)
        mx = x.max(axis=axis, keepdims=True)
        return mx + cp.log(cp.exp(x - mx).sum(axis=axis, keepdims=True))

    rng = np.random.default_rng(seed)               # 亂數在 CPU 產生 (不依賴 cuRAND)，Sinkhorn 在 GPU 做
    P = np.empty((B, n, n), np.float64)
    for b in range(B):
        s = cp.asarray(rng.standard_normal((n, n))) * scale
        for _ in range(iters):
            s -= lse(s, 1)
            s -= lse(s, 0)
        P[b] = cp.asnumpy(cp.exp(s))
    del s
    cp.get_default_memory_pool().free_all_blocks()
    return P


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--blocks", type=int, default=4, help="幾個 block")
    ap.add_argument("--n", type=int, default=N_DEFAULT, help="矩陣大小 n x n (隨機產生時)")
    ap.add_argument("--input", default="", help="讀取 .npy 檔，(n, m) 或 (B, n, m)")
    ap.add_argument("--maximize", action="store_true", help="輸入是機率矩陣，要最大化總和")
    ap.add_argument("--dtype", choices=["float32", "float64"], default="float32", help="GPU 計算精度")
    ap.add_argument("--threads", type=int, default=THREADS_DEFAULT, help="每個矩陣用幾個 GPU 執行緒")
    ap.add_argument("--gpu-chunk", type=int, default=0, help="每批送進 GPU 幾個 block (0 = 自動)")
    ap.add_argument("--show", type=int, default=20, help="驗證表最多列出幾個 block")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    # ---- 準備矩陣 ----
    t = time.perf_counter()
    if args.input:
        M = np.load(args.input).astype(np.float64)
        if M.ndim == 2:
            M = M[None]
        desc = f"檔案 {args.input}"
    else:
        print(f"產生 {args.blocks} 個 {args.n}x{args.n} 雙隨機矩陣 ...", flush=True)
        M = make_random_P(args.blocks, args.n, args.seed)
        args.maximize = True
        desc = "隨機的雙隨機矩陣 (Sinkhorn)"
    if M.shape[1] > M.shape[2]:
        sys.exit(f"列數 {M.shape[1]} 不可大於行數 {M.shape[2]}，請先轉置矩陣")
    cost = -M if args.maximize else M            # 最大化總機率 = 最小化 -P
    B, n, m = cost.shape
    label = "總機率" if args.maximize else "總成本"
    print(f"矩陣：{desc}，{B} 個 block，每個 {n}x{m}，"
          f"{'最大化總機率 (成本 = -P)' if args.maximize else '最小化總成本'}，"
          f"GPU 精度 {args.dtype}  (準備 {time.perf_counter() - t:.1f} s)")

    # ---- 預熱 GPU (第一次要編譯 kernel，不計時) ----
    solve_gpu(cost[:1], args.dtype, args.threads, 1)

    # ---- 各方法計時 ----
    def timed(f, *a, **kw):
        t = time.perf_counter()
        r = f(*a, **kw)
        return time.perf_counter() - t, r

    res = {"gpu": timed(solve_gpu, cost, args.dtype, args.threads, args.gpu_chunk, verbose=True)}
    print("CPU 計算中 ...", flush=True)
    res["scipy"] = timed(solve_cpu, cost)
    if B > 1:
        res["scipy-mt"] = timed(solve_cpu, cost, multithread=True)

    names = {"scipy": "CPU 直接算 (SciPy)", "scipy-mt": "CPU 多執行緒", "gpu": "GPU 批次"}
    base = res["scipy"][0]
    print(f"\n【執行時間】(含 CPU <-> GPU 資料傳輸)")
    print(f"{'方法':<18}{'總時間 (s)':>12}{'每個 block (s)':>16}{'加速':>8}")
    for meth in ["scipy", "scipy-mt", "gpu"]:
        if meth in res:
            dt = res[meth][0]
            print(f"{names[meth]:<18}{dt:>12.3f}{dt / B:>16.3f}{base / dt:>7.1f}x")

    # ---- 驗證：GPU vs CPU 直接算 ----
    a_gpu, a_cpu = res["gpu"][1], res["scipy"][1]
    rep = verify(cost, a_gpu, a_cpu, values=M)
    print(f"\n【正確性驗證】GPU vs CPU 直接算")
    print(f"{'block':>6}{'GPU ' + label:>16}{'CPU ' + label:>16}{'差異':>11}{'配對合法':>9}"
          f"{'配對相同的列':>14}{'結果':>6}")
    for r in rep[:args.show]:
        print(f"{r['block']:>6}{r['val_gpu']:>16.6f}{r['val_cpu']:>16.6f}{r['diff']:>11.1e}"
              f"{'是' if r['valid'] else '否':>9}{r['same_rows']:>10}/{n:<4}{'OK' if r['ok'] else '錯誤!':>6}")
    if B > args.show:
        print(f"{'...':>6}  (其餘 {B - args.show} 個 block 省略，用 --show 調整)")

    if "scipy-mt" in res:
        idx = np.arange(B)[:, None], np.arange(n)
        mt_ok = np.allclose(cost[idx[0], idx[1], res["scipy-mt"][1]].sum(1),
                            cost[idx[0], idx[1], a_cpu].sum(1), atol=1e-9)
        print(f"\nCPU 多執行緒 vs CPU 直接算：{'一致' if mt_ok else '不一致!'}")

    n_ok = sum(r["ok"] for r in rep)
    n_diff = sum(r["same_rows"] < n for r in rep)
    print(f"\n總結：{n_ok}/{B} 個 block 通過驗證" + ("，GPU 結果正確" if n_ok == B else "，有錯誤!"))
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
        print(f"{i:>6}{g:>8}{c:>8}{M[0, i, g]:>12.6f}" + ("" if g == c else "  (配對不同)"))

    sys.exit(0 if n_ok == B else 1)


if __name__ == "__main__":
    main()
