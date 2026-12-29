"""
lsap_gpu 和 SciPy 的速度比較 (單一矩陣，float64)。結果存到 results/lsap_<名稱>.json。
  python v7_lsap_v2/compare_lsap.py --name test [--n 512 1024 2048]
numpy 欄：numpy 進 numpy 出，含傳輸。cupy 欄：資料已在 GPU。
"""
import argparse, json, os, sys, time
import numpy as np, cupy as cp
from scipy.optimize import linear_sum_assignment as lsa
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from lsap_gpu import linear_sum_assignment as gpu                # noqa: E402
from lsap_problems import make                                   # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--n", type=int, nargs="+", default=[256, 512, 1024, 2048, 4096, 8192]); ap.add_argument("--repeat", type=int, default=7)
a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8", errors="replace")
path = os.path.join(HERE, "results", f"lsap_{a.name}.json")
if os.path.exists(path):
    sys.exit(f"{path} 已存在，請換一個 --name")
sync = cp.cuda.Device().synchronize; out = []


def tm(f, rep):
    f(); T = []
    for _ in range(rep):
        sync(); t = time.perf_counter(); f(); sync(); T.append((time.perf_counter() - t) * 1e3)
    return T


for n in a.n:
    for kind in ("均勻", "2D距離", "高維距離", "機率P", "整數1-100", "乘積", "長方形"):
        if kind == "乘積" and n > 2048:
            continue
        c = np.random.default_rng(0).random((n // 2, n)) if kind == "長方形" else make(kind, n)
        s = []
        for _ in range(1 if n > 2048 else 3):
            t = time.perf_counter(); r, x = lsa(c); s.append((time.perf_counter() - t) * 1e3)
        C = cp.asarray(c); best = c[r, x].sum(); info = {}
        i, j = gpu(c, info=info, cpu_below=0); gap = float(c[i, j].sum() - best); info = {k: info[k] for k in ("free", "rounds", "crit", "total")}
        T = {"numpy": tm(lambda: gpu(c, cpu_below=0), a.repeat), "cupy": tm(lambda: gpu(C), a.repeat)}
        if 1024 <= n <= 2048:
            T["只有C"] = tm(lambda: gpu(C, scaling=False, rounds0=0), 3); T["B+C"] = tm(lambda: gpu(C, scaling=False), 3)
        med = {k: float(np.median(v)) for k, v in T.items()}; ss = float(np.median(s))
        out.append({"n": n, "kind": kind, "scipy": ss, **med, "gap": gap, "raw": {"scipy": s, **T}, **info})
        print(f"n={n} {kind}: SciPy {ss:.1f}  " + "  ".join(f"{k} {v:.1f} ({ss / v:.1f}x)" for k, v in med.items()) + f"  [{min(T['cupy']):.1f}~{max(T['cupy']):.1f}] 差 {gap:.0e}  剩 {info['free']} 列 {info['crit']} 步", flush=True)
        del C; cp.get_default_memory_pool().free_all_blocks()
json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1); print("已存到", path)
