"""
計時公平性稽核：換 100 個沒用來量過單執行緒的矩陣、每輪隨機順序、替 CPU 找最快的設定。結果存到 results/audit_timing_<名稱>.json。
  python -W ignore v7_lsap_v2/audit_timing.py --name test
"""
import argparse, io, json, lzma, os, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, cupy as cp
from scipy.optimize import linear_sum_assignment as lsa
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, os.path.join(ROOT, "gpu_hungarian")]
import lsap_gpu as v1, lsap_gpu_v2 as v2, hungarian_batch_v4 as v4, hungarian_batch_v7 as v7   # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--repeat", type=int, default=3)
a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8", errors="replace"); path = os.path.join(HERE, "results", f"audit_timing_{a.name}.json")
if os.path.exists(path):
    sys.exit(f"{path} 已存在")
DIR = os.environ.get("TANGAROA_DIR", os.path.join(ROOT, "data", "tangaroa_logits")); IDX = np.arange(5, 100, 10); g = np.random.default_rng(7); sync = cp.cuda.Device().synchronize


def lse(x, ax):
    q = x.max(ax, keepdims=True); return q + cp.log(cp.exp(x - q).sum(ax, keepdims=True))


def sink(l, tau):
    s = l / tau
    for _ in range(30):
        s = s - lse(s, 1); s = s - lse(s, 0)
    return cp.exp(s)


def get(k):
    z = np.load(io.BytesIO(lzma.open(os.path.join(DIR, f"shard_{k:02d}.bs.npz.xz")).read()), allow_pickle=False); b = z["logits_bs"]; n, K = int(z["n"]), int(z["K"])
    return np.ascontiguousarray(b.T).view(np.float32).reshape(n, K, K)[IDX].copy(), float(z["tau"])


with ThreadPoolExecutor(2) as p:
    X = list(p.map(get, range(10)))
L = np.concatenate([x for x, _ in X]); tau = X[0][1]; del X; out = {}
prob = {"logits": np.ascontiguousarray(L.transpose(0, 2, 1)), "P": np.stack([cp.asnumpy(sink(cp.asarray(l), tau).T) for l in L])}; r = np.arange(L.shape[1]); T = np.ascontiguousarray


def mt(S, w):
    with ThreadPoolExecutor(w) as p:
        return list(p.map(lambda s: lsa(s, True)[1], S))


def batch(f, S, b, up=True):                                      # up = 資料先放好在 GPU (不計時)
    A = []; t = 0.
    for i in range(0, len(S), b):
        h = -S[i:i + b]; c = cp.asarray(h) if up else h; sync(); q = time.perf_counter(); x = f(c if up else cp.asarray(c)); x = x if up else cp.asnumpy(x); sync(); t += time.perf_counter() - q; A += list(cp.asnumpy(x)); del c
    return A, t


def each(f, S, up=True):
    A = []; M = []
    for s in S:
        s = cp.asarray(s) if up else s; sync(); q = time.perf_counter(); x = f(s); sync(); M.append(time.perf_counter() - q); A.append(cp.asnumpy(x) if up else x)
    return A, M


def inv(f):                                                       # 解轉置問題，再換回「位置 -> 候選」
    def h(s):
        x = f(s); y = np.empty_like(x); y[x] = np.arange(len(x)); return y
    return h


u16 = lambda c: v7.solve(c, bits=16)                              # noqa: E731
for p, S in prob.items():
    ref = np.array([s[r, x].astype(np.float64).sum() for s, x in zip(S, mt(S, 16))]); D = {}; O = {}
    J = {f"SciPy {w} 緒": (lambda w=w: (lambda q: (mt(S, w), time.perf_counter() - q))(time.perf_counter())) for w in (4, 8, 12, 16, 20, 28)}
    J.update({"v2": lambda: each(lambda s: v2.linear_sum_assignment(s, True)[1], S), "v1": lambda: each(lambda s: v1.linear_sum_assignment(s, True)[1], S), "v2 含傳輸": lambda: each(lambda s: v2.linear_sum_assignment(s, True)[1], S, False)})
    for b in (10, 25, 50, 100):
        J[f"v7 u16 批{b}"] = lambda b=b: batch(u16, S, b); J[f"v7 f32 批{b}"] = lambda b=b: batch(v7.solve, S, b)
    J["v4 批50"] = lambda: batch(v4.solve, S, 50); J["v7 u16 批50 含傳輸"] = lambda: batch(u16, S, 50, False); J["v7 f32 批50 含傳輸"] = lambda: batch(v7.solve, S, 50, False)
    for w in (v1, v2):
        [w.linear_sum_assignment(cp.asarray(s), True) for s in S[:3]]; w.linear_sum_assignment(S[0], True)
    for f in (u16, v7.solve, v4.solve):
        [f(-cp.asarray(S[:b])) for b in (2, 25, 40)]
    for q in range(a.repeat):
        for k in g.permutation(list(J)):
            A, t = J[k](); cp.get_default_memory_pool().free_all_blocks(); D.setdefault(k, []).append(np.asarray(t).tolist() if np.ndim(t) else t / len(S))
            O[k] = max(O.get(k, 0), max(abs(float(b - s[r, x].astype(np.float64).sum())) for b, s, x in zip(ref, S, A)))
    one = {"SciPy 單緒": lambda s: lsa(s, True)[1], "SciPy 單緒 (先轉好 float64)": None, "SciPy 單緒 (解轉置)": None}
    for i in g.permutation(len(S)):                               # 單執行緒 CPU：各跑 1 次，順序隨機
        s = S[i]; c = -s.astype(np.float64); ct = T(c.T)
        for k in g.permutation(list(one)):
            q = time.perf_counter(); x = lsa(s, True)[1] if k == "SciPy 單緒" else lsa(c)[1] if "float64" in k else inv(lambda z: lsa(z)[1])(ct); D.setdefault(k, [[]])[0].append(time.perf_counter() - q)
            O[k] = max(O.get(k, 0), abs(float(ref[i] - s[r, x].astype(np.float64).sum())))
    print(f"\n== {p}：每個矩陣 ms (各輪平均的中位數 [最小~最大])，總分最大差")
    for k, v in D.items():
        e = np.array([np.mean(x) for x in v]) * 1e3; print(f"  {k:26} {np.median(e):8.1f} [{e.min():.1f}~{e.max():.1f}]  差 {O[k]:.1e}", flush=True)
    s = np.array(D["SciPy 單緒"][0]); t = np.median(np.array(D["v2"]), 0); f = s / t; B = [(lambda j: s[j].mean() / t[j].mean())(g.integers(0, len(s), len(s))) for _ in range(4000)]
    print(f"  SciPy 單緒 / v2 (同一矩陣配對)：總時間比 {s.mean() / t.mean():.1f} (bootstrap 95% {np.percentile(B, 2.5):.1f}~{np.percentile(B, 97.5):.1f})，每個矩陣的倍數中位 {np.median(f):.1f}，範圍 {f.min():.1f}~{f.max():.1f}")
    out[p] = dict(sec=D, gap=O)
print(subprocess.run(["nvidia-smi", "--query-gpu=clocks.sm,power.draw,temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip())
json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False); print("已存到", path)
