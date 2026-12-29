"""
v4 (hungarian_batch_v4.py) 的正確性與效能實驗。不會修改任何現有檔案，結果存到 v7_lsap_v2/results/<名稱>/。

P 的來源 (--source)：
  model  : gs3dnet 訓練好的模型 (預設用 gs3dnet/checkpoints/gs3dnet.pt，可用 --ckpt 指定)
  file   : 讀 --input 的 .npy，shape (B, n, m) 的機率矩陣 P (例如論文作者提供的)
  random : 隨機分數經 Sinkhorn，--n 決定大小、--scale 決定難度

實驗內容：
  1. 檢查輸入 (NaN、每列總和、難度)
  2. 正確性：v4 float32 / float64 的總機率 vs SciPy 最佳解
  3. 速度：SciPy 單執行緒、SciPy 多執行緒、v4，輪流執行多次取中位數
     - 每次計時前，同一個方法先跑一次不計時 (讓時脈回到工作狀態)
     - SciPy 多執行緒的時間包含把 P 從 GPU 搬到 CPU (實際流程中 P 在 GPU 上)
     - SciPy 單執行緒只量一部分矩陣再換算，所以標示為「換算」
  4. 用每個 block 的時間推算論文三個資料集 (只有 n = 512 時)

執行 (在 repo 根目錄)：
  python -W ignore v7_lsap_v2/run_v4.py --name test --quick
  python -W ignore v7_lsap_v2/run_v4.py --name model_40ep
  python -W ignore v7_lsap_v2/run_v4.py --name nyx --source file --input P_nyx.npy
"""
import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "gpu_hungarian"))

import cupy as cp                                                    # noqa: E402
import scipy                                                         # noqa: E402
from scipy.optimize import linear_sum_assignment                     # noqa: E402
from hungarian_batch_v4 import auto_threads, shared_bytes, solve     # noqa: E402

SHARED_LIMIT = 48 * 1024
OK_GAP = 1e-6                            # 總機率差距在此以內視為正確 (float32 捨入誤差實測約 5e-8)
# 論文：block 8^3 的 block 數、GPU 數、每個成員的重建時間 (s)。Red Sea 由 160.37 KB / 60 bytes 推得 (跳過全零 block)
PAPER = [("Nyx", 512, 27.0), ("Red Sea", 2737, 148.2), ("Climate", 221184, 589.8)]


# ---------------------------------------------------------------- 環境
def cpu_name():
    try:
        if os.name == "nt":
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        with open("/proc/cpuinfo") as f:
            return next(line.split(":", 1)[1].strip() for line in f if "model name" in line)
    except Exception:
        return platform.processor()


def gpu_state():
    """(時脈 MHz, 溫度 C, 使用率 %)；讀不到時回傳 None。"""
    try:
        o = subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,temperature.gpu,utilization.gpu",
                            "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
        return tuple(int(x) for x in o.strip().splitlines()[0].split(","))
    except Exception:
        return None


def environment():
    prop = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    return {"time": datetime.now().isoformat(timespec="seconds"),
            "gpu": prop["name"].decode(), "gpu_sm": cp.cuda.Device().attributes["MultiProcessorCount"],
            "gpu_mem_GB": round(prop["totalGlobalMem"] / 2**30, 1),
            "cuda_arch": cp.cuda.Device().compute_capability,
            "cpu": cpu_name(), "cpu_threads": os.cpu_count(), "os": platform.platform(),
            "python": platform.python_version(), "numpy": np.__version__,
            "scipy": scipy.__version__, "cupy": cp.__version__}


# ---------------------------------------------------------------- P 的來源；都回傳 GPU 上的成本 -P (float32)
def load_costs(a):
    if a.source == "file":
        if not a.input:
            sys.exit("--source file 需要 --input 指定 .npy 檔")
        P = np.load(a.input, mmap_mode="r")                          # 不必整個檔案讀進記憶體
        if P.ndim == 2:
            P = P[None]
        if P.ndim != 3 or P.shape[1] > P.shape[2]:
            sys.exit(f"P 的 shape 需為 (B, n, m) 且 n <= m，現在是 {P.shape}")
        # 檔案比需要的多時，平均分散地取樣，避免只取到同一個區域的 block
        idx = np.unique(np.linspace(0, len(P) - 1, min(len(P), max(a.blocks))).astype(int))
        C = cp.empty((len(idx),) + P.shape[1:], cp.float32)
        for i in range(0, len(idx), 64):
            C[i:i + 64] = cp.asarray(-np.asarray(P[idx[i:i + 64]], np.float32))
        return C, f"檔案 {os.path.basename(a.input)}，共 {len(P)} 個，取 {len(idx)} 個"
    if a.source == "model":
        import shutil
        import tempfile
        sys.path.insert(0, os.path.join(ROOT, "gs3dnet"))
        import common
        import hungarian_512_bench as hb
        ck = os.path.abspath(a.ckpt or os.path.join(common.CKPT_DIR, "gs3dnet.pt"))
        import torch
        ep = torch.load(ck, map_location="cpu")["args"]["epochs"]
        with tempfile.TemporaryDirectory() as tmp:                   # model_costs 固定讀 CKPT_DIR/gs3dnet.pt
            shutil.copy(ck, os.path.join(tmp, "gs3dnet.pt"))
            old, common.CKPT_DIR = common.CKPT_DIR, tmp
            try:
                C = hb.model_costs(max(a.blocks), a.seed)
            finally:
                common.CKPT_DIR = old
        return C, f"模型 {os.path.basename(ck)} (訓練 {ep} epochs)"
    # random
    B, n = max(a.blocks), a.n
    rng = np.random.default_rng(a.seed)
    C = cp.empty((B, n, n), cp.float32)

    def lse(x, ax):
        mx = x.max(axis=ax, keepdims=True)
        return mx + cp.log(cp.exp(x - mx).sum(axis=ax, keepdims=True))
    for b in range(B):
        s = cp.asarray(rng.standard_normal((n, n), dtype=np.float32)) * a.scale
        for _ in range(20):
            s -= lse(s, 1)
            s -= lse(s, 0)
        C[b] = -cp.exp(s)
    return C, f"隨機分數 (標準差 {a.scale})"


def check_input(C):
    B, n, m = C.shape
    if shared_bytes(n, m, 4) > SHARED_LIMIT:
        sys.exit(f"{n}x{m} 需要 {shared_bytes(n, m, 4) / 1024:.1f} KB shared memory，超過 v4 的 48 KB 上限 (float32 約 4000x4000)")
    bad = sum(int((~cp.isfinite(C[i:i + 64])).any(axis=(1, 2)).sum()) for i in range(0, B, 64))
    if bad:
        sys.exit(f"有 {bad} 個矩陣含 NaN 或 inf，v4 不支援，請先檢查 P 的來源")
    k = min(B, 64)
    st = cp.zeros(k, cp.uint64)
    solve(C[:k], steps=st)
    info = {"n": n, "m": m, "matrices": B,
            "row_sum_max_error": float(cp.abs(C[:k].sum(axis=2) + 1).max()),
            "row_max_x_m_median": float(cp.median(-C[:k].min(axis=2)) * m),
            "steps_per_row": float(st.astype(cp.float64).mean()) / n}
    print(f"  矩陣 {B} 個 {n}x{m}；每列總和與 1 的最大差 {info['row_sum_max_error']:.1e}")
    print(f"  難度：平均每列搜尋 {info['steps_per_row']:.1f} 步 (越多越難)；"
          f"每列最大機率是均勻分布的 {info['row_max_x_m_median']:.1f} 倍")
    if info["row_sum_max_error"] > 0.05:
        print("  注意：每列總和離 1 很遠，請確認輸入是 Sinkhorn 之後的 P，而不是原始分數")
    return info


# ---------------------------------------------------------------- 正確性
def correctness(C, pool, limit):
    k = min(len(C), limit)
    n = C.shape[1]
    r = np.arange(n)
    acc = {t: {"matrices": k, "valid": 0, "exact": 0, "max_gap": 0.0} for t in ("float32", "float64")}
    f64_ok = shared_bytes(n, C.shape[2], 8) <= SHARED_LIMIT
    if not f64_ok:
        acc.pop("float64")
    step = max(1, min(64, int(256 * 2**20 // (n * C.shape[2] * 8))))
    for i in range(0, k, step):
        sub = C[i:min(i + step, k)]
        host = cp.asnumpy(sub).astype(np.float64)
        ref = list(pool.map(lambda c: linear_sum_assignment(c)[1], host))
        for t, v in acc.items():
            a = cp.asnumpy(solve(sub, dtype=getattr(cp, t), order="auto" if t == "float64" else None))
            for c, x, y in zip(host, a, ref):
                if x.min() < 0 or x.max() >= c.shape[1] or len(np.unique(x)) != n:
                    continue
                gap = float(c[r, x].sum() - c[r, y].sum())           # 成本差 = 少拿到的總機率
                v["valid"] += 1
                v["exact"] += gap <= 1e-11
                v["max_gap"] = max(v["max_gap"], gap)
    for t, v in acc.items():
        v["pass"] = bool(v["valid"] == k and v["max_gap"] <= OK_GAP)
        print(f"  v4 {t}：配對合法 {v['valid']}/{k}，和 SciPy 完全同分 {v['exact']}/{k}，"
              f"最大差距 {v['max_gap']:.1e} -> {'通過' if v['pass'] else '失敗!'}")
    return acc


# ---------------------------------------------------------------- 速度
def timed(f):
    cp.cuda.Device().synchronize()
    t = time.perf_counter()
    f()
    cp.cuda.Device().synchronize()
    return (time.perf_counter() - t) * 1e3


def speed(C, pool, a):
    rows = []

    def scipy_mt(sub):
        list(pool.map(lambda c: linear_sum_assignment(c)[1], cp.asnumpy(sub)))

    k1 = min(len(C), a.single_blocks)
    one = cp.asnumpy(C[:k1])
    linear_sum_assignment(one[0])
    single = []
    for _ in range(3):
        t = time.perf_counter()
        for c in one:
            linear_sum_assignment(c)
        single.append((time.perf_counter() - t) * 1e3 / k1)
    single = float(np.median(single))
    print(f"  SciPy 單執行緒：每個矩陣 {single:.2f} ms (量 {k1} 個)")
    print(f"\n  {'矩陣數':>6}{'SciPy 1 緒(換算)':>18}{'SciPy ' + str(a.cpu_threads) + ' 緒':>16}{'v4':>12}"
          f"{'v4 範圍':>16}{'比 1 緒':>10}{'比多緒':>10}")
    for B in a.blocks:
        if B > len(C):
            print(f"  {B:>6}  略過：只有 {len(C)} 個矩陣")
            continue
        sub = C[:B]
        methods = {"scipy_mt": lambda: scipy_mt(sub), "v4": lambda: solve(sub)}
        for T in a.threads_sweep:
            methods[f"v4_T{T}"] = lambda T=T: solve(sub, threads=T)
        for f in methods.values():                                   # 預熱：編譯 kernel，不計時
            f()
        rec = {k: [] for k in methods}
        for _ in range(a.repeat):                                    # 輪流執行，溫度和時脈變化不會偏向某一方
            for k, f in methods.items():
                f()                                                  # 先跑一次不計時：CPU 計算時 GPU 閒置會降時脈，
                rec[k].append(timed(f))                              # 沒有這一次的話，排在 SciPy 後面的方法會偏慢
        med = {k: float(np.median(v)) for k, v in rec.items()}
        row = {"blocks": B, "v4_threads": auto_threads(B, *C.shape[1:]), "scipy_1t_ms_extrapolated": single * B,
               "scipy_mt_ms": med["scipy_mt"], "scipy_mt_min": min(rec["scipy_mt"]), "scipy_mt_max": max(rec["scipy_mt"]),
               "v4_ms": med["v4"], "v4_min": min(rec["v4"]), "v4_max": max(rec["v4"]),
               "speedup_vs_1t": single * B / med["v4"], "speedup_vs_mt": med["scipy_mt"] / med["v4"]}
        row.update({f"{k}_ms": med[k] for k in med if k.startswith("v4_T")})
        row["gpu_clock_temp_util"] = gpu_state()
        rows.append(row)
        rng = f"{row['v4_min']:.1f}-{row['v4_max']:.1f}"
        print(f"  {B:>6}{row['scipy_1t_ms_extrapolated']:>16.0f}ms{med['scipy_mt']:>14.1f}ms{med['v4']:>10.1f}ms"
              f"{rng:>18}{row['speedup_vs_1t']:>9.1f}x{row['speedup_vs_mt']:>9.1f}x", flush=True)
        if a.threads_sweep:
            print("         " + "  ".join(f"T={T}: {med[f'v4_T{T}']:.1f}ms" for T in a.threads_sweep))
    return single, rows


def paper_estimate(single, rows):
    """用最大批次的每 block 時間推算論文資料集 (假設 P 的難度相同，單張 GPU)。"""
    r = rows[-1]
    mt, v4 = r["scipy_mt_ms"] / r["blocks"], r["v4_ms"] / r["blocks"]
    out = []
    print(f"\n  {'資料集':<10}{'block 數':>10}{'SciPy 1 緒':>14}{'SciPy 多緒':>14}{'v4 (1 GPU)':>14}{'論文總重建時間':>16}")
    for name, B, total in PAPER:
        out.append({"dataset": name, "blocks": B, "scipy_1t_s": single * B / 1e3, "scipy_mt_s": mt * B / 1e3,
                    "v4_s": v4 * B / 1e3, "paper_total_reconstruction_s": total})
        print(f"  {name:<10}{B:>12}{single * B / 1e3:>13.1f}s{mt * B / 1e3:>13.1f}s{v4 * B / 1e3:>13.1f}s{total:>17.1f}s")
    print("  註：在本機推算，論文使用 V100 (Climate 為 8 張)，只能看數量級，不能直接和論文時間相除")
    return out


def main():
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--name", required=True, help="這次實驗的名稱 (結果資料夾名稱)")
    ap.add_argument("--source", choices=["model", "file", "random"], default="random")
    ap.add_argument("--input", default="", help="--source file 的 .npy 檔，內容是 P (不是 -P)")
    ap.add_argument("--ckpt", default="", help="--source model 的 checkpoint")
    ap.add_argument("--n", type=int, default=512, help="--source random 的矩陣大小 (block 6/8/10/12 -> 216/512/1000/1728)")
    ap.add_argument("--scale", type=float, default=1.0, help="--source random 的分數標準差")
    ap.add_argument("--blocks", type=int, nargs="+", default=[1, 16, 64, 256, 1024])
    ap.add_argument("--repeat", type=int, default=7, help="每個方法執行幾次 (取中位數)")
    ap.add_argument("--cpu-threads", type=int, default=os.cpu_count())
    ap.add_argument("--single-blocks", type=int, default=32, help="SciPy 單執行緒量幾個矩陣")
    ap.add_argument("--check-blocks", type=int, default=1024, help="正確性最多檢查幾個矩陣")
    ap.add_argument("--threads-sweep", type=int, nargs="*", default=[], help="v4 另外測這些 thread 數，例如 64 128 256")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true", help="快速試跑：最多 64 個矩陣、重複 3 次")
    a = ap.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="replace")
    if a.quick:
        a.blocks, a.repeat, a.check_blocks, a.single_blocks = [16, 64], 3, 64, 8
    a.blocks = sorted(set(a.blocks))
    out = os.path.join(HERE, "results", a.name)
    if os.path.exists(os.path.join(out, "result.json")):
        sys.exit(f"{out} 已經有結果，請換一個 --name，避免覆蓋")

    env = environment()
    print(f"[環境] {env['gpu']} ({env['gpu_sm']} SM, {env['gpu_mem_GB']} GB) | {env['cpu']} ({env['cpu_threads']} 執行緒)")
    g = gpu_state()
    if g and g[2] > 20:
        print(f"  注意：GPU 使用率已經有 {g[2]}%，請先關掉其他使用 GPU 的程式，否則時間不準")

    print("\n[1/4] 準備 P")
    C, desc = load_costs(a)
    cp.get_default_memory_pool().free_all_blocks()
    if "torch" in sys.modules:
        sys.modules["torch"].cuda.empty_cache()
    print(f"  來源：{desc}")
    info = check_input(C)
    with ThreadPoolExecutor(a.cpu_threads) as pool:
        print("\n[2/4] 正確性 (和 SciPy 比較)")
        acc = correctness(C, pool, a.check_blocks)
        cp.get_default_memory_pool().free_all_blocks()
        print(f"\n[3/4] 速度 (每個方法 {a.repeat} 次，取中位數)")
        single, rows = speed(C, pool, a)
    print("\n[4/4] 推算論文資料集")
    est = paper_estimate(single, rows) if rows and C.shape[1:] == (512, 512) else []
    if not est:
        print("  略過 (只有 512x512 才推算)")

    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "result.json"), "w", encoding="utf-8") as f:
        json.dump({"environment": env, "arguments": vars(a), "source": desc, "input": info, "correctness": acc,
                   "scipy_1t_ms_per_matrix": single, "speed": rows, "paper_estimate": est},
                  f, ensure_ascii=False, indent=2)
    if rows:
        with open(os.path.join(out, "speed.csv"), "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    ok = all(v["pass"] for v in acc.values())
    print(f"\n正確性{'通過' if ok else '失敗!'}；結果已存到 {out}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
