"""
真實資料測試：data/tangaroa_logits (1000 個 1728x1728 的模型分數)。結果存到 results/tangaroa_<名稱>.json。
  python -W ignore v7_lsap_v2/test_tangaroa.py --name test --shards 0 --limit 10
兩個問題：logits = 直接最大化分數；P = 專案目前的作法 (Sinkhorn 30 次後在 P 上解)。
單一矩陣：scipy / lap (CPU 單執行緒)、lsap v1 / v2 (GPU)。整批：scipy_mt (多執行緒)、v4 / v7 (GPU 批次)。
"""
import argparse, io, json, lzma, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, cupy as cp
from scipy.optimize import linear_sum_assignment as lsa
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, os.path.join(ROOT, "gpu_hungarian")]
import lsap_gpu as v1, lsap_gpu_v2 as v2, hungarian_batch_v4 as v4, hungarian_batch_v7 as v7   # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--shards", type=int, nargs="+", default=list(range(10))); ap.add_argument("--limit", type=int, default=100)
ap.add_argument("--cpu", type=int, default=10, help="每個 shard 用幾個矩陣量單執行緒 CPU"); ap.add_argument("--batch", type=int, default=50); ap.add_argument("--lap", default="", help="lap 套件的資料夾")
ap.add_argument("--dir", default=os.environ.get("TANGAROA_DIR", os.path.join(ROOT, "data", "tangaroa_logits")))
a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8", errors="replace"); path = os.path.join(HERE, "results", f"tangaroa_{a.name}.json")
if os.path.exists(path):
    sys.exit(f"{path} 已存在，請換一個 --name")
if a.lap:
    sys.path.append(a.lap)
try:
    import lap
except ImportError:
    lap = None
sync = cp.cuda.Device().synchronize; THRESH, DR = 0.00717324, 0.525998                          # 和資料附的 benchmark 相同
pool = ThreadPoolExecutor(os.cpu_count())


def load(k):
    z = np.load(io.BytesIO(lzma.open(os.path.join(a.dir, f"shard_{k:02d}.bs.npz.xz")).read()), allow_pickle=False); d = {x: z[x] for x in z.files}
    n, K = int(d["n"]), int(d["K"]); d["logits"] = np.ascontiguousarray(d.pop("logits_bs").T).view(np.float32).reshape(n, K, K); return d


def lse(x, ax):
    q = x.max(ax, keepdims=True); return q + cp.log(cp.exp(x - q).sum(ax, keepdims=True))


def sinkhorn(l, tau):                                             # l[候選, 位置]；次數與順序由 ref_pipeline 反推
    s = cp.clip(l, -200, 200) / tau
    for _ in range(30):
        s = s - lse(s, 1); s = s - lse(s, 0)
    return cp.exp(s)


def timed(f):
    sync(); t = time.perf_counter(); x = f(); sync(); return x, (time.perf_counter() - t) * 1e3


R = {p: {} for p in ("logits", "P")}; SE = {}; vox = 0; cert_bad = 0; warm = False


def rec(p, name, k, idx, ms, A, S, best, d):                      # S[b] = 位置 x 候選 的分數；best = SciPy 最佳總分
    e = R[p].setdefault(name, dict(ms=[], gap=[], valid=0, count=0, same_ref=[])); e["ms"] += list(ms); r = np.arange(S.shape[1])
    for i, x in zip(idx, A):
        ok = len(np.unique(x)) == len(r) and x.min() >= 0; e["valid"] += int(ok); e["count"] += 1
        e["gap"].append(float(best[i] - S[i][r, x].astype(np.float64).sum())); e["same_ref"].append(float((x == d["ref_logits" if p == "logits" else "ref_pipeline"][i]).mean()))
        g = d["gt"][i]
        if len(idx) == len(S) and g.max() - g.min() >= THRESH:
            SE.setdefault(f"{p} {name}", [0., 0]); SE[f"{p} {name}"][0] += float(((d["x_cand"][i][x] - g) ** 2).sum()); SE[f"{p} {name}"][1] += len(r)


for k in a.shards:
    d = load(k); n = min(a.limit, len(d["logits"])); L = d["logits"][:n]; tau = float(d["tau"]); T0 = time.time()
    for p in ("logits", "P"):
        if p == "logits":
            S = np.ascontiguousarray(L.transpose(0, 2, 1))
        else:
            S = np.empty_like(S)
            for b in range(n):
                S[b] = cp.asnumpy(sinkhorn(cp.asarray(L[b]), tau).T)
        r = np.arange(S.shape[1])
        x, ms = timed(lambda: list(pool.map(lambda s: lsa(s, True)[1], S))); best = np.array([s[r, y].astype(np.float64).sum() for s, y in zip(S, x)])
        rec(p, "scipy_mt", k, range(n), [ms / n], x, S, best, d); rec(p, "ref_logits", k, range(n), [], d["ref_logits"][:n], S, best, d); rec(p, "ref_pipeline", k, range(n), [], d["ref_pipeline"][:n], S, best, d); rec(p, "gt_assign", k, range(n), [], d["gt_assign"][:n], S, best, d)
        idx = np.linspace(0, n - 1, min(n, a.cpu)).astype(int)
        for name, f in [("scipy", lambda s: lsa(s, True)[1])] + ([("lap", lambda s: lap.lapjv(-s.astype(np.float64))[1])] if lap else []):
            for b in idx:
                x, ms = timed(lambda: f(S[b])); rec(p, name, k, [b], [ms], [x], S, best, d)
        if not warm:                                              # 編譯與暖機不計時
            for _ in range(3):
                for m in (v1, v2):
                    m.linear_sum_assignment(cp.asarray(S[0]), True); m.linear_sum_assignment(S[0], True)
        for name, m, up in (("lsap_v1", v1, True), ("lsap_v2", v2, True), ("lsap_v2 含傳輸", v2, False)):
            A, M = [], []
            for b in range(n):
                s = cp.asarray(S[b]) if up else S[b]; x, ms = timed(lambda: m.linear_sum_assignment(s, True)[1]); A.append(cp.asnumpy(x)); M.append(ms)
            rec(p, name, k, range(n), M, A, S, best, d)
        for b in range(0, n, 10):                                 # 抽查最佳性證明 (整數對偶變數)，不計時
            i = {}; x = v2.linear_sum_assignment(cp.asarray(S[b]), True, info=i)[1]; Q = i["C"] - i["U"][:, None] - i["V"][None]
            cert_bad += not (int(Q.min()) >= 0 and int(cp.abs(Q[cp.arange(len(r)), x]).max()) == 0)
            del i, Q
        cp.get_default_memory_pool().free_all_blocks()
        for name, f in (("v4 f32", v4.solve), ("v7 f32", v7.solve), ("v7 u16", lambda c: v7.solve(c, bits=16))):
            A, M = [], []
            for b in range(0, n, a.batch):
                C = -cp.asarray(S[b:b + a.batch])
                if not warm:
                    f(C[:2])
                x, ms = timed(lambda: f(C)); A += list(cp.asnumpy(x)); M += [ms / len(C)] * len(C); del C
            rec(p, name, k, range(n), M, A, S, best, d); cp.get_default_memory_pool().free_all_blocks()
        warm = True
        print(f"shard {k} {p} ({time.time() - T0:.0f}s): " + " | ".join(f"{q} {np.mean(e['ms'][-n:]):.1f}" for q, e in R[p].items() if e["ms"]), flush=True)
    json.dump(dict(result=R, psnr={q: 20 * np.log10(DR) - 10 * np.log10(s / c) for q, (s, c) in SE.items()}, certificate_failures=cert_bad, args=vars(a)), open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1); del d, L, S
print("\n每個矩陣的時間 (ms) 與答案")
for p in R:
    for q, e in R[p].items():
        t = np.array(e["ms"] or [np.nan]); print(f"  {p:6} {q:14} 平均 {t.mean():8.1f} 中位 {np.median(t):8.1f} 範圍 {t.min():.1f}~{t.max():.1f} | 合法 {e['valid']}/{e['count']} 最大落差 {max(e['gap']):.2e} 同參考解 {np.mean(e['same_ref']):.3f}")
print("PSNR_L", {q: round(float(20 * np.log10(DR) - 10 * np.log10(s / c)), 3) for q, (s, c) in SE.items()}); print("最佳性證明失敗", cert_bad, "；已存到", path)
