"""
獨立稽核 test_tangaroa.py 的流程與計算原理 (正確性部分)。結果存到 results/audit_<名稱>.json。
  python -W ignore v7_lsap_v2/audit_tangaroa.py --name test [--shards 0]
最佳性不靠 SciPy 也不信任求解器回報的對偶值：任何一組列價格 u 都給出下界 sum(u) + sum_j min_i(c_ij - u_i)，
配對總成本 = 下界 (差在捨入內) 就是數學證明。這裡用原始 float32 成本以 float64 重算。
"""
import argparse, importlib.util, io, itertools, json, lzma, os, sys
import numpy as np, cupy as cp
from scipy.optimize import linear_sum_assignment as lsa
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE); sys.path[:0] = [HERE, os.path.join(ROOT, "gpu_hungarian")]
import lsap_gpu as v1, lsap_gpu_v2 as v2, hungarian_batch_v4 as v4, hungarian_batch_v7 as v7   # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--shards", type=int, nargs="+", default=list(range(10)))
a = ap.parse_args(); sys.stdout.reconfigure(encoding="utf-8", errors="replace"); path = os.path.join(HERE, "results", f"audit_{a.name}.json")
if os.path.exists(path):
    sys.exit(f"{path} 已存在")
DIR = os.environ.get("TANGAROA_DIR", os.path.join(ROOT, "data", "tangaroa_logits")); out = {}

# ---- 1. 暴力列舉所有排列，不靠任何求解器 ----
g = np.random.default_rng(5); bad = {k: 0 for k in ("scipy", "v1", "v2", "v4 f64", "v7 f64")}; N = 0
for n in (2, 3, 4, 5, 6, 7):
    pm = np.array(list(itertools.permutations(range(n))))
    for q in range(25):
        c = g.normal(size=(n, n)) * 10 if q % 2 else g.integers(-3, 4, (n, n)).astype(float)
        best = c[np.arange(n), pm].sum(1).max(); N += 1; r = np.arange(n)
        A = {"scipy": lsa(c, True)[1], "v1": v1.linear_sum_assignment(c, True, cpu_below=0)[1], "v2": v2.linear_sum_assignment(c, True, cpu_below=0)[1],
             "v4 f64": cp.asnumpy(v4.solve(cp.asarray(-c[None]), dtype=cp.float64))[0], "v7 f64": cp.asnumpy(v7.solve(cp.asarray(-c[None])))[0]}
        for k, x in A.items():
            bad[k] += not (sorted(x) == list(r) and abs(c[r, x].sum() - best) < 1e-9)
print(f"1. 暴力列舉 {N} 個小矩陣 (2~7)，錯誤數：{bad}", flush=True); out["brute_force"] = dict(count=N, bad=bad)


def lse(x, ax):
    q = x.max(ax, keepdims=True); return q + cp.log(cp.exp(x - q).sum(ax, keepdims=True))


def sink(l, tau, it, first=1, dt=cp.float32):
    s = cp.clip(l, -200, 200).astype(dt) / tau
    for _ in range(it):
        s = s - lse(s, first); s = s - lse(s, 1 - first)
    return s


def certify(S, x, u):                                             # S：要最大化的分數 (列 = 位置)；u：任意列價格 (最小化 -S)
    c = -S.astype(cp.float64); r = cp.arange(len(c)); low = u.sum() + (c - u[:, None]).min(0).sum(); return float(c[r, x].sum() - low)


spec = importlib.util.spec_from_file_location("official_loader", os.path.join(DIR, "load_shard.py")); off = importlib.util.module_from_spec(spec); spec.loader.exec_module(off)
cert = {"logits": [], "P": []}; refgap = {"logits": [], "P": []}; keys = []; loader_ok = True; perm_ok = True; scan = {}; stoch = []; theory = []; mut = []; gtrank = []; taus = set();
for k in a.shards:
    z = np.load(io.BytesIO(lzma.open(os.path.join(DIR, f"shard_{k:02d}.bs.npz.xz")).read()), allow_pickle=False); d = {x: z[x] for x in z.files}
    n, K = int(d["n"]), int(d["K"]); L = np.ascontiguousarray(d.pop("logits_bs").T).view(np.float32).reshape(n, K, K); tau = float(d["tau"]); taus.add(tau)
    if k == a.shards[0]:
        loader_ok = np.array_equal(off.load_shard(os.path.join(DIR, f"shard_{k:02d}.bs.npz.xz"))["logits"], L)
    keys += [(int(t), *map(int, b)) for t, b in zip(d["t"], d["block_xyz"])]; rr = np.arange(K)
    perm_ok &= all((np.sort(d[x], 1) == rr).all() for x in ("ref_logits", "ref_pipeline", "gt_assign"))
    gtrank.append(np.array([np.abs(np.sort(x)[np.argsort(np.argsort(y))] - x[q]).max() for x, y, q in zip(d["x_cand"], d["gt"], d["gt_assign"])]))
    for b in range(n):
        l = cp.asarray(L[b]); s30 = sink(l, tau, 30)
        for p, S in (("logits", l.T), ("P", cp.exp(s30).T)):
            S = cp.ascontiguousarray(S); i = {}; x = v2.linear_sum_assignment(S, True, info=i)[1]
            C64 = -S.astype(cp.float64); lo, hi = float(C64.min()), float(C64.max()); u = cp.ldexp(i["U"].astype(cp.float64), int(np.frexp(hi - lo)[1]) - 52)   # 只是候選價格，錯了也只會讓下界變差
            u = (C64 - (C64 - u[:, None]).min(0)[None]).min(1); del i, C64
            assert len(cp.unique(x)) == K; cert[p].append(certify(S, x, u)); q = cp.asarray(d["ref_logits" if p == "logits" else "ref_pipeline"][b]); refgap[p].append(certify(S, q, u))
            if b % 25 == 0:                                       # 稽核工具本身要抓得到錯：把答案改壞
                y = x.copy(); y[0], y[1] = x[1], x[0]; mut.append((p, certify(S, y, u), float((S[0, x[0]].astype(float) + S[1, x[1]] - S[0, x[1]] - S[1, x[0]]))))
        if b % 10 == 0:
            P = cp.exp(s30.astype(cp.float64)); stoch.append((float(cp.abs(P.sum(1) - 1).max()), float(cp.abs(P.sum(0) - 1).max())))
            # 原理：P = D1 exp(L / tau) D2，所以在 log P 上解 = 在 logits 上解
            s = sink(l, tau, 30, dt=cp.float64).T; o = v2.linear_sum_assignment(cp.ascontiguousarray(s), True)[1]; r = cp.arange(K); f = l.T.astype(cp.float64)
            theory.append(float(f[r, cp.asarray(d["ref_logits"][b])].sum() - f[r, o].sum()))
            q = cp.asarray(d["ref_pipeline"][b])
            for it in (20, 25, 28, 29, 30, 31, 32, 35, 40):
                for first in (1, 0):
                    S = cp.ascontiguousarray(cp.exp(sink(l, tau, it, first)).T); x = v2.linear_sum_assignment(S, True)[1]; S = S.astype(cp.float64)
                    scan.setdefault(f"{it}/{first}", []).append((float(S[r, x].sum() - S[r, q].sum()), float((x == q).mean())))
    print(f"shard {k}: 最佳性差距上限 logits {max(cert['logits'][-n:]):.1e} P {max(cert['P'][-n:]):.1e}；參考解 logits {max(refgap['logits'][-n:]):.1e} P {max(refgap['P'][-n:]):.1e}", flush=True)
xyz = np.array(keys); gr = np.concatenate(gtrank)
print("2. 資料：讀取結果與官方程式相同", loader_ok, "| 參考解都是排列", perm_ok, "| 區塊不重複", len(set(keys)), "/", len(keys), "| tau", taus, "| t", sorted(set(xyz[:, 0].tolist())), "| 座標", [sorted(set(xyz[:, i].tolist())) for i in (1, 2, 3)], "| gt_assign 與『依大小對應』的候選值最大差", gr.max())
print("3. 最佳性 (float64 重算，不信任求解器)", {p: f"{len(v)} 個，差距上限最大 {max(v):.1e}，最小 {min(v):.1e}" for p, v in cert.items()})
m = np.array([(x, y) for p, x, y in mut if p == "logits"]); print(f"4. 改壞答案：{len(m)} 次交換，差距 {m[:, 0].min():.2e}~{m[:, 0].max():.1f}，和真實損失最多差 {np.abs(m[:, 0] - m[:, 1]).max():.1e}")
print("5. log P 與 logits 同解：目標值最大差", max(map(abs, theory)), "| P 的列和 / 欄和與 1 的最大差", np.max(stoch, 0))
print("6. Sinkhorn 設定 (次數/先正規化的軸)：ref_pipeline 在 P 上的平均落差、最大落差、相同比例"); [print("  ", q, f"{np.mean([x for x, _ in v]):.2e} {np.max([x for x, _ in v]):.2e} {np.mean([y for _, y in v]):.4f}") for q, v in scan.items()]
out.update(cert=cert, refgap=refgap, mutation=mut, theory=theory, stochastic=stoch, sinkhorn_scan={q: np.mean(v, 0).tolist() for q, v in scan.items()}, loader_ok=bool(loader_ok), unique=len(set(keys)))
json.dump(out, open(path, "w", encoding="utf-8"), ensure_ascii=False); print("已存到", path)
