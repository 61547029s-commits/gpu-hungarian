"""
欄位競爭對策的比較：lsap_gpu (v1) 和 lsap_gpu_v2 交錯執行。結果存到 results/contention_<名稱>.json。
  python v7_lsap_v2/compare_contention.py --name test
GPU 有其他程式在用時，看最小值與步數 (不受干擾) 比較可靠。
"""
import argparse, json, os, sys, time
import numpy as np, cupy as cp
from scipy.optimize import linear_sum_assignment as lsa
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import lsap_gpu as v1, lsap_gpu_v2 as v2                         # noqa: E402
from lsap_problems import make                                   # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--n", type=int, nargs="+", default=[1024, 2048, 4096]); ap.add_argument("--repeat", type=int, default=15)
a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8", errors="replace")
path = os.path.join(HERE, "results", f"contention_{a.name}.json")
if os.path.exists(path):
    sys.exit(f"{path} 已存在，請換一個 --name")
F = {"v1": lambda c, i: v1.linear_sum_assignment(c, info=i), "v1 eps": lambda c, i: v1.linear_sum_assignment(c, info=i, eps_end=.004), "v2": lambda c, i: v2.linear_sum_assignment(c, info=i)}
sync = cp.cuda.Device().synchronize; out = []; ratio = []
for n in a.n:
    for kind in ("均勻", "2D距離", "高維距離", "機率P", "整數1-10", "整數1-100", "整數1-10000", "乘積"):
        if kind == "乘積" and n > 2048:
            continue
        c = np.random.default_rng(0).integers(1, int(kind[4:]) + 1, (n, n)).astype(float) if kind[:2] == "整數" else make(kind, n)
        t = time.perf_counter(); r, x = lsa(c); s = (time.perf_counter() - t) * 1e3; best = c[r, x].sum(); C = cp.asarray(c)
        T = {k: [] for k in F}; X = {k: [] for k in F}; gap = 0
        for q in range(a.repeat + 1):
            for k, f in F.items():
                i = {}; sync(); t = time.perf_counter(); u, w = f(C, i); sync(); d = (time.perf_counter() - t) * 1e3
                gap = max(gap, abs(float(c[cp.asnumpy(u), cp.asnumpy(w)].sum() - best)))
                if q:
                    T[k].append(d); X[k].append([float(i["free"]), float(i["retry"]), float(i["crit"])])
        mn = {k: min(v) for k, v in T.items()}; md = {k: float(np.median(v)) for k, v in T.items()}; st = {k: np.median(v, 0).tolist() for k, v in X.items()}
        out.append({"n": n, "kind": kind, "scipy": s, "min": mn, "median": md, "free_retry_crit": st, "gap": gap, "raw": T}); ratio.append(mn["v1"] / mn["v2"])
        print(f"n={n} {kind}: SciPy {s:.0f} | 最小 " + " ".join(f"{k} {v:.1f}" for k, v in mn.items()) + f" (v2 比 v1 {mn['v1'] / mn['v2']:.2f}x) | 中位 " + " ".join(f"{v:.1f}" for v in md.values()) + " | 剩/重做/關鍵步 " + " ".join("%.0f/%.0f/%.0f" % tuple(v) for v in st.values()) + f" | 差 {gap:.0e}", flush=True)
        del C; cp.get_default_memory_pool().free_all_blocks()
print(f"v2 比 v1 幾何平均 {np.exp(np.mean(np.log(ratio))):.2f}x")
json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1); print("已存到", path)
