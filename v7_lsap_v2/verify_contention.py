"""
獨立驗證 lsap_gpu_v2 的結論：換多組亂數種子、每次隨機打亂執行順序、逐一關閉對策。結果存到 results/verify_<名稱>.json。
  python v7_lsap_v2/verify_contention.py --name test
每個答案另用 SciPy 的總成本核對；倍數用「同一輪、同一矩陣」的配對中位數。
"""
import argparse, json, os, subprocess, sys, time
import numpy as np, cupy as cp
from scipy.optimize import linear_sum_assignment as lsa
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import lsap_gpu as v1, lsap_gpu_v2 as v2                         # noqa: E402
from lsap_problems import make                                   # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--n", type=int, nargs="+", default=[1024, 2048, 4096])
ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3, 4, 5]); ap.add_argument("--repeat", type=int, default=7)
a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8", errors="replace")
path = os.path.join(HERE, "results", f"verify_{a.name}.json")
if os.path.exists(path):
    sys.exit(f"{path} 已存在，請換一個 --name")
F = {"v1": (v1, {}), "v1 eps": (v1, dict(eps_end=.004)), "v2": (v2, {}), "v2 無快取": (v2, dict(cache=False)),
     "v2 無換手": (v2, dict(steal=False)), "v2 無分散換手": (v2, dict(spread=False, steal=False))}
KEYS = ("free", "retry", "crit", "same_sink")
sync = cp.cuda.Device().synchronize; order = np.random.default_rng(99); out = []


def gpu_state():
    q = "clocks.sm,clocks.mem,power.draw,temperature.gpu"
    return subprocess.run(["nvidia-smi", "--query-gpu=" + q, "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()


for n in a.n:
    for kind in ("均勻", "2D距離", "高維距離", "機率P", "整數1-10", "整數1-100", "整數1-10000", "乘積"):
        if kind == "乘積" and n > 2048:
            continue
        for seed in a.seeds[:1] if kind == "乘積" else a.seeds:   # 乘積矩陣沒有亂數
            c = np.random.default_rng(seed).integers(1, int(kind[4:]) + 1, (n, n)).astype(float) if kind[:2] == "整數" else make(kind, n, seed)
            S = []
            for _ in range(3 if n <= 2048 and kind != "乘積" else 1):
                t = time.perf_counter(); r, x = lsa(c); S.append((time.perf_counter() - t) * 1e3)
            best = c[r, x].sum(); C = cp.asarray(c); T = {k: [] for k in F}; X = {k: [] for k in F}; gap = 0.; bad = 0
            for q in range(a.repeat + 1):                         # 第 0 輪是暖機
                for k in order.permutation(list(F)):
                    m, kw = F[k]; i = {}; sync(); t = time.perf_counter(); u, w = m.linear_sum_assignment(C, info=i, **kw); sync(); d = (time.perf_counter() - t) * 1e3
                    u, w = cp.asnumpy(u), cp.asnumpy(w); bad += len(np.unique(u)) != n or len(np.unique(w)) != n; gap = max(gap, abs(float(c[u, w].sum() - best)))
                    if q:
                        T[k].append(d); X[k].append([int(i.get(z, -1)) for z in KEYS])
            out.append(dict(n=n, kind=kind, seed=seed, scipy=S, raw=T, stat=X, gap=gap, tol=float(n * np.abs(c).max() * 4e-15), invalid=int(bad), gpu=gpu_state()))
            del C; cp.get_default_memory_pool().free_all_blocks()
        R = [o for o in out if o["n"] == n and o["kind"] == kind]
        med = {k: np.median([np.median(o["raw"][k]) for o in R]) for k in F}; ratio = [np.median(np.array(o["raw"]["v1"]) / o["raw"]["v2"]) for o in R]
        print(f"n={n} {kind}: SciPy {np.median([np.median(o['scipy']) for o in R]):.1f} | " + " ".join(f"{k} {v:.1f}" for k, v in med.items()) + f" | v1/v2 {np.median(ratio):.2f}x ({min(ratio):.2f}~{max(ratio):.2f}) | 剩 " + "/".join(f"{np.mean([np.mean(np.array(o['stat'][k])[:, 0]) for o in R]):.0f}" for k in F)
              + f" | 重做/同終點 {sum(np.array(o['stat']['v2'])[:, 1].sum() for o in R)}/{sum(np.array(o['stat']['v2'])[:, 3].sum() for o in R)} | 差 {max(o['gap'] for o in R):.0e} {'合格' if all(o['gap'] <= o['tol'] and not o['invalid'] for o in R) else '不合格'} | {R[-1]['gpu']}", flush=True)
json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1); print("已存到", path)
