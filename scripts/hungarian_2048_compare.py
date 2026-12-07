"""
2048 x 2048 指派問題：只比較「CPU 多執行緒 (SciPy)」和「GPU 批次 (hungarian_batch_v2 kernel)」

和 hungarian_2048.py 的差別：
  1. 不跑 CPU 單執行緒 (800 個 block 時那一段最久，GPU 全程閒置)
  2. 成本矩陣直接以 float32 存在 CPU 記憶體 (每個 block 16 MB，原本 float64 + 複製一份 = 64 MB)
     800 個 block 約 13 GB；超過可用記憶體會先警告，避免用到硬碟分頁檔
  3. GPU 改成「多個 CUDA stream 輪流送小批次」：
       - 每個小批次 (sub) 預設只有 GPU 同時可容納 CUDA block 數的一半
       - 一個 stream 在複製資料時，其他 stream 的 kernel 繼續算 (傳輸和計算重疊)
       - 前一批剩下最慢的幾個矩陣還在跑時，下一批的 kernel 就能補上空出來的 SM (減少拖尾)
     kernel 本身沿用 hungarian_batch_v2.py，沒有修改
  4. 成本 = -P (最大化總機率)

執行：
  python -W ignore scripts/hungarian_2048_compare.py                    # 40 個隨機 2048x2048 block
  python -W ignore scripts/hungarian_2048_compare.py --blocks 800
  python -W ignore scripts/hungarian_2048_compare.py --workers 20       # CPU 執行緒數
  python -W ignore scripts/hungarian_2048_compare.py --streams 1        # 關掉重疊，和舊作法比較
  python -W ignore scripts/hungarian_2048_compare.py --sub 16           # 手動指定每個小批次幾個 block
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))  # 讓 scripts/ 能 import gpu_hungarian

import argparse
import ctypes
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.optimize import linear_sum_assignment

N_DEFAULT = 2048


# ---------------------------------------------------------------- 工具
def available_ram():
    """目前可用的實體記憶體 (bytes)，取不到時回傳 None。"""
    try:
        class MemStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        ms = MemStatus()
        ms.dwLength = ctypes.sizeof(MemStatus)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms))
        return ms.ullAvailPhys
    except Exception:
        try:
            return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        except Exception:
            return None


def make_costs(B, n, seed, scale=3.0, iters=20, batch=8):
    """
    產生 B 個 n x n 成本矩陣 = -P，P 是 Sinkhorn 正規化後的雙隨機矩陣。
    亂數在 CPU 產生 (不依賴 cuRAND)，Sinkhorn 在 GPU 上一次做 batch 個；結果直接寫進 float32 陣列。
    """
    import cupy as cp

    def lse(x, axis):
        mx = x.max(axis=axis, keepdims=True)
        return mx + cp.log(cp.exp(x - mx).sum(axis=axis, keepdims=True))

    rng = np.random.default_rng(seed)
    cost = np.empty((B, n, n), np.float32)
    for i in range(0, B, batch):
        k = min(batch, B - i)
        s = cp.asarray(rng.standard_normal((k, n, n), dtype=np.float32))
        s *= scale
        for _ in range(iters):
            s -= lse(s, 2)                    # 每列和為 1
            s -= lse(s, 1)                    # 每行和為 1
        s = -cp.exp(s)                        # 成本 = -P
        s.get(out=cost[i:i + k])
    del s
    cp.get_default_memory_pool().free_all_blocks()
    return cost


# ---------------------------------------------------------------- CPU 多執行緒
def solve_cpu_mt(cost, workers):
    """SciPy linear_sum_assignment，多執行緒同時算多個 block。回傳 (B, n) int32。"""
    B, n, _ = cost.shape
    out = np.empty((B, n), np.int32)

    def one(b):
        out[b] = linear_sum_assignment(cost[b])[1]

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, range(B)))
    return out


# ---------------------------------------------------------------- GPU 批次
def gpu_plan(n, m, threads, sub, streams):
    """算出 kernel 參數、GPU 同時可容納幾個 CUDA block，以及小批次大小。"""
    import cupy as cp
    from gpu_hungarian.hungarian_batch_v2 import _kernel
    cpt = (m + threads - 1) // threads
    kern = _kernel("float", cpt)
    shmem = n * 4 + 2 * m * 4 + 32 * 4 + 32 * 4 + 16          # 和 hungarian_batch_v2 相同
    dev = cp.cuda.Device()
    n_sm = dev.attributes["MultiProcessorCount"]
    per_sm = cp.cuda.driver.occupancyMaxActiveBlocksPerMultiprocessor(kern.kernel.ptr, threads, shmem)
    slots = n_sm * per_sm
    if sub <= 0:
        sub = max(1, slots // 2)
    # GPU 記憶體只需要 streams 個小批次的緩衝區
    cp.get_default_memory_pool().free_all_blocks()
    free, _ = cp.cuda.runtime.memGetInfo()
    per_buf = sub * n * m * 4
    while streams > 1 and streams * per_buf > free * 0.7:
        streams -= 1
    while sub > 1 and streams * sub * n * m * 4 > free * 0.7:
        sub //= 2
    return dict(kern=kern, shmem=shmem, cpt=cpt, n_sm=n_sm, per_sm=per_sm, slots=slots,
                sub=sub, streams=streams, threads=threads)


def solve_gpu(cost, plan):
    """
    GPU 批次求解。cost: (B, n, m) float32 numpy (C-contiguous)。回傳 (B, n) int32。
    小批次輪流交給不同 stream：複製 (H2D) -> kernel；所有結果寫進同一個 GPU 輸出陣列，最後一次拿回。
    """
    import cupy as cp
    B, n, m = cost.shape
    sub, ns, T = plan["sub"], plan["streams"], plan["threads"]
    kern, shmem = plan["kern"], plan["shmem"]
    bufs = [cp.empty((sub, n, m), cp.float32) for _ in range(ns)]
    out = cp.empty((B, n), cp.int32)
    streams = [cp.cuda.Stream(non_blocking=True) for _ in range(ns)]
    for t, i in enumerate(range(0, B, sub)):
        k = min(sub, B - i)
        s, buf = streams[t % ns], bufs[t % ns]
        with s:
            # 同一個 stream 會先等上一個 kernel 用完這個緩衝區才複製；其他 stream 的 kernel 照常執行
            buf[:k].set(cost[i:i + k], stream=s)
            kern((k,), (T,), (buf, np.int32(n), np.int32(m), out[i:i + k]), shared_mem=shmem)
    for s in streams:
        s.synchronize()
    res = out.get()
    del bufs, out
    cp.get_default_memory_pool().free_all_blocks()
    return res


# ---------------------------------------------------------------- 驗證
def verify(cost, a_gpu, a_cpu, rtol=1e-5):
    """逐 block 比較：配對是否合法、總成本 (float64 計算) 是否和 CPU 相同。"""
    B, n, m = cost.shape
    rows = np.arange(n)
    rep = []
    for b in range(B):
        g, c = a_gpu[b], a_cpu[b]
        valid = g.min() >= 0 and g.max() < m and len(np.unique(g)) == n
        tg = float(cost[b, rows, g].astype(np.float64).sum())
        tc = float(cost[b, rows, c].astype(np.float64).sum())
        diff = tg - tc                                      # > 0 代表 GPU 比較差
        tol = rtol * max(1.0, abs(tc))
        rep.append(dict(block=b, valid=valid, tot_gpu=tg, tot_cpu=tc, diff=diff,
                        same_rows=int((g == c).sum()), ok=bool(valid and abs(diff) <= tol)))
    return rep


# ---------------------------------------------------------------- 主程式
def main():
    ap = argparse.ArgumentParser(description="2048x2048 指派問題：CPU 多執行緒 vs GPU 批次")
    ap.add_argument("--blocks", type=int, default=40, help="幾個 block")
    ap.add_argument("--n", type=int, default=N_DEFAULT, help="矩陣大小 n x n")
    ap.add_argument("--workers", type=int, default=os.cpu_count(), help="CPU 執行緒數")
    ap.add_argument("--threads", type=int, default=256, help="GPU 每個矩陣的執行緒數")
    ap.add_argument("--sub", type=int, default=0, help="GPU 每個小批次幾個 block (0 = 自動)")
    ap.add_argument("--streams", type=int, default=3, help="GPU 同時使用幾個 stream (1 = 不重疊)")
    ap.add_argument("--show", type=int, default=10, help="驗證表最多列出幾個 block")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--force", action="store_true", help="記憶體不足時仍然執行")
    args = ap.parse_args()

    import cupy as cp
    B, n = args.blocks, args.n

    # ---- 記憶體檢查 ----
    need = B * n * n * 4
    avail = available_ram()
    print(f"成本矩陣：{B} 個 {n}x{n} float32，共 {need / 2**30:.1f} GB"
          + (f" (目前可用記憶體 {avail / 2**30:.1f} GB)" if avail else ""))
    if avail and need > 0.8 * avail and not args.force:
        sys.exit("記憶體不足，會用到硬碟分頁檔而嚴重變慢。請減少 --blocks，或加上 --force 強制執行。")

    # ---- 產生矩陣 ----
    t = time.perf_counter()
    print("產生矩陣中 (Sinkhorn) ...", flush=True)
    cost = make_costs(B, n, args.seed)
    print(f"  完成 ({time.perf_counter() - t:.1f} s)")

    # ---- GPU 設定與預熱 (編譯 kernel，不計時) ----
    plan = gpu_plan(n, n, args.threads, args.sub, args.streams)
    solve_gpu(cost[:1], plan)
    dev = cp.cuda.Device()
    gpu_name = cp.cuda.runtime.getDeviceProperties(dev.id)["name"].decode()
    print(f"\nGPU：{gpu_name}，{plan['n_sm']} 個 SM × 每個 SM {plan['per_sm']} 個矩陣 "
          f"= 同時最多 {plan['slots']} 個矩陣")
    print(f"     每個小批次 {plan['sub']} 個 block，{plan['streams']} 個 stream，"
          f"每個矩陣 {plan['threads']} threads")
    print(f"CPU：{args.workers} 個執行緒 (SciPy linear_sum_assignment)")

    # ---- 計時 ----
    t = time.perf_counter()
    a_gpu = solve_gpu(cost, plan)
    t_gpu = time.perf_counter() - t
    print(f"\nGPU 批次完成：{t_gpu:.2f} s", flush=True)

    print("CPU 多執行緒計算中 ...", flush=True)
    t = time.perf_counter()
    a_cpu = solve_cpu_mt(cost, args.workers)
    t_cpu = time.perf_counter() - t
    print(f"CPU 多執行緒完成：{t_cpu:.2f} s")

    print(f"\n【執行時間】({B} 個 {n}x{n} block，GPU 含 CPU <-> GPU 資料傳輸)")
    print(f"{'方法':<14}{'總時間 (s)':>12}{'每個 block (ms)':>17}{'block/s':>10}{'相對 CPU':>10}")
    for name, dt in [("CPU 多執行緒", t_cpu), ("GPU 批次", t_gpu)]:
        print(f"{name:<14}{dt:>12.2f}{dt * 1000 / B:>17.1f}{B / dt:>10.2f}{t_cpu / dt:>9.2f}x")

    # ---- 驗證 ----
    rep = verify(cost, a_gpu, a_cpu)
    print(f"\n【正確性驗證】GPU vs CPU (總機率 = -總成本)")
    print(f"{'block':>6}{'GPU 總機率':>14}{'CPU 總機率':>14}{'差異':>11}{'配對合法':>9}{'配對相同的列':>14}{'結果':>6}")
    for r in rep[:args.show]:
        print(f"{r['block']:>6}{-r['tot_gpu']:>14.6f}{-r['tot_cpu']:>14.6f}{abs(r['diff']):>11.1e}"
              f"{'是' if r['valid'] else '否':>9}{r['same_rows']:>10}/{n:<4}{'OK' if r['ok'] else '錯誤!':>6}")
    if B > args.show:
        print(f"{'...':>6}  (其餘 {B - args.show} 個 block 省略，用 --show 調整)")

    n_ok = sum(r["ok"] for r in rep)
    n_diff = sum(r["same_rows"] < n for r in rep)
    max_diff = max(abs(r["diff"]) for r in rep)
    print(f"\n總結：{n_ok}/{B} 個 block 通過驗證，最大差異 {max_diff:.1e}"
          + ("，GPU 結果正確" if n_ok == B else "，有錯誤!"))
    if n_diff:
        print(f"  註：{n_diff} 個 block 的配對和 CPU 不完全相同但總機率相同 (有多組並列最佳解)。")
    sys.exit(0 if n_ok == B else 1)


if __name__ == "__main__":
    main()
