"""
hungarian_batch_v8 的獨立驗證 (和 test_v8.py 分開寫)。
  python verify_v8.py [--v100] [--shards 0 1 ...]
A. 檢查器本身：故意弄壞的答案必須被抓到
B. 整數矩陣 + 整數 v0：float32 沒有捨入，總分必須和 SciPy 完全相同
C. 很差的 v0：隨機、反號、極大值
D. 穩定性：重跑、分批大小、thread 數、預取、矩陣順序、輸入不可被改、大 n
E. 成本尺度懸殊的矩陣：float32 和 v7 比 (檢查 v8 的保護)
F. 1000 個真實 P：(1) 合法 (2) 對 SciPy 的差 (3) 對偶下界 (由 SciPy 的答案求出對偶；下界對任何對偶都成立，所以不必相信 SciPy) (4) 用 NumPy float64 重算的 P 再比一次
"""
import argparse, io, json, lzma, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument("--v100", action="store_true"); ap.add_argument("--shards", type=int, nargs="*", default=list(range(10))); a = ap.parse_args()
if a.v100:
    import v100_emulate as E; E.compiler._get_arch = lambda: "70"
import numpy as np, cupy as cp                                          # noqa: E402
from concurrent.futures import ThreadPoolExecutor                       # noqa: E402
from scipy.optimize import linear_sum_assignment as lsa                 # noqa: E402
import hungarian_batch_v8 as v8                                         # noqa: E402
free = cp.get_default_memory_pool().free_all_blocks
BAD = []; OUT = {"arch": "compute_70" if a.v100 else "native"}


def check(name, ok, info=""):
    print(("通過 " if ok else "失敗 ") + name, info, flush=True)
    if not ok: BAD.append(name)


def legal(x, n): return bool((np.sort(x, -1) == np.arange(n)).all())
def tot(h, x): return float(h[np.arange(len(x)), x].sum())
def opt(h): return tot(h, lsa(h)[1])


def cert(c, x, iters=3000):
    """由配對 x 求對偶 (殘餘圖最短路)，回傳對偶下界 (float64)：任何配對的總分都 >= 它。x 是精確最佳解時才會收斂、下界才緊"""
    c = cp.asarray(c, cp.float64); x = cp.asarray(x); n = len(x); r = cp.arange(n); own = c[r, x]; W = c[:, x] - own[:, None]; d = cp.zeros(n)
    for k in range(iters):
        e = cp.minimum(d, (d[:, None] + W).min(0)); done = k % 8 == 7 and float((d - e).max()) < 1e-15; d = e
        if done: break
    v = cp.zeros(n); v[x] = d
    return float((c - v[None]).min(1).sum() + v.sum())


g = np.random.default_rng(20261230)
print("== A 檢查器"); c = g.random((600, 600)); x = lsa(c)[1]; ok0 = tot(c, x) - cert(c, x); y = x.copy(); y[[3, 77]] = y[[77, 3]]; z = tot(c, y) - cert(c, x); real = tot(c, y) - tot(c, x)
check("SciPy 的答案差距約 0", abs(ok0) < 1e-9, f"{ok0:.1e}"); check("對調兩列後抓得到", abs(z - real) < 1e-9 and real > 1e-3, f"實際變差 {real:.3f}，檢查器 {z:.3f}"); y = x.copy(); y[0] = y[1]; check("重複的欄抓得到", not legal(y, 600))

print("== B 整數 (必須完全相同)")
for n in (256, 511, 1024, 1500, 1728):
    for hi in (3, 50, 1000, 30000):
        h = g.integers(-hi, hi + 1, (4, n, n)).astype(float); C = cp.asarray(h, cp.float32); best = [opt(p) for p in h]; bad = []
        for nm, v0 in (("估計 v", None), ("v0 整數亂數", g.integers(-hi, hi + 1, (4, n))), ("v0 = 0", np.zeros((4, n)))):
            q = cp.asnumpy(v8.solve(C, warm=True, v0=None if v0 is None else cp.asarray(v0, cp.float32)))
            if not legal(q, n) or [tot(p, r) for p, r in zip(h, q)] != best: bad.append(nm)
        if bad: check(f"n={n} 範圍 ±{hi}", False, bad)
check("整數矩陣 80 個 x 3 種起點全部完全相同", not [b for b in BAD if b.startswith("n=")])

print("== C 很差的 v0 (均勻亂數 1024，4 個)"); n = 1024; h = g.random((4, n, n)).astype(np.float32).astype(float); C = cp.asarray(h, cp.float32); best = np.array([opt(p) for p in h]); r = g.standard_normal((4, n)); OUT["v0"] = {}
for nm, v0 in {"亂數 x1": r, "亂數 x10": 10 * r, "反號的估計": -cp.asnumpy(v8.estimate(C)), "亂數 x1e3": 1e3 * r, "亂數 x1e5": 1e5 * r, "亂數 x1e7": 1e7 * r, "全部 1e8": np.full((4, n), 1e8)}.items():
    for bits in (None, 16):
        q = cp.asnumpy(v8.solve(C, bits=bits, v0=cp.asarray(v0, cp.float32))); gap = max(abs(tot(p, s) - b) for p, s, b in zip(h, q, best)); OUT["v0"][f"{nm} {bits or 32}"] = [legal(q, n), gap]
        print(f"   {nm:10s} {bits or 'f32'} 合法 {legal(q, n)} 總分差 {gap:.1e} (最佳約 {best.mean():.2f})")

print("== D 穩定性"); n = 1728; U = g.standard_normal((24, n, 5)); L = U @ g.standard_normal((24, 5, n)); h = -np.exp(L - L.max(2, keepdims=True)); h /= -h.sum(2, keepdims=True); C = cp.asarray(h, cp.float32); h = cp.asnumpy(C).astype(float); keep = C.copy()
best = np.array([opt(p) for p in h]); gp = lambda q: max(abs(tot(p, s) - b) for p, s, b in zip(h, cp.asnumpy(q), best)); qb = float((h.max(2) - h.min(2)).sum(1).min() / 65534)
for bits in (None, 16):
    f64 = 5e-6 if bits is None else qb                                  # 16-bit：理論量化上限 (每列刻度的總和)
    t = f"{bits or 'f32'} "; ref = v8.solve(C, bits=bits); check(t + "合法且最佳", legal(cp.asnumpy(ref), n) and gp(ref) < f64, f"差 {gp(ref):.1e}，上限 {f64:.1e}")
    check(t + "重跑 20 次逐一相同", all(bool((v8.solve(C, bits=bits) == ref).all()) for _ in range(20)))
    s = [v8.solve(C, bits=bits, chunk=k) for k in (1, 5, 7, 24)]; check(t + "分批 1/5/7/24", all(legal(cp.asnumpy(q), n) and gp(q) < f64 for q in s), f"逐一相同 {[bool((q == ref).all()) for q in s]}")
    p = cp.asarray(g.permutation(24)); q = v8.solve(C[p], bits=bits); check(t + "打亂矩陣順序", bool((q == ref[p]).all()))
    s = {(T, pf): v8.solve(C, bits=bits, threads=T, prefetch=pf) for T in (32, 64, 128, 256, 512, 1024) for pf in (False, True)}; check(t + "thread 32~1024、有無預取", all(legal(cp.asnumpy(q), n) and gp(q) < f64 for q in s.values()), f"最大差 {max(gp(q) for q in s.values()):.1e}")
    q = v8.solve(cp.asarray(C.transpose(0, 2, 1), order="C").transpose(0, 2, 1), bits=bits); check(t + "不連續的輸入", bool((q == ref).all())); check(t + "輸入沒被改", bool((C == keep).all()))
del C, keep, L, U; free()
for n in (3000, 4096, 4800, 5000):
    h = g.random((1, n, n)).astype(np.float32)
    try: q = cp.asnumpy(v8.solve(cp.asarray(h)))[0]; b = opt(h[0].astype(float)); e = tot(h[0].astype(float), q) - b; check(f"n={n}", legal(q, n) and abs(e) < 1e-4, f"差 {e:.1e}")
    except Exception as ex: print(f"   n={n} 不能執行：{type(ex).__name__} {str(ex)[:90]}"); OUT[f"n{n}"] = str(ex)[:200]
    free()

print("== E 成本尺度懸殊 (float32，n=1024，各 4 個；標準：誤差 <= 總分的 1e-4 或 v7 的 10 倍)"); n = 1024; r = lambda: g.random((4, n, n)); w7 = v8.v7; OUT["scale"] = {}
def kinds():
    yield "均勻", r()
    for nm, i in (("一格 1e6", (slice(None), 5, 7)), ("一列 x1e6", (slice(None), 5)), ("一行 x1e6", (slice(None), slice(None), 5)), ("半數列 x1000", (slice(None), slice(512)))): d = r(); d[i] *= 1e3 if "半" in nm else 1e6; yield nm, d
    for q in (.3, .9):
        for big in (10, 1e3, 1e6): d = r(); d[g.random(d.shape) < q] = big; yield f"{q:.0%} 填 {big:g} 表示禁止", d
for nm, d in kinds():
    C = cp.asarray(d, cp.float32); h = cp.asnumpy(C).astype(float); b = np.array([opt(p) for p in h]); e = []
    for m in (w7, v8): q = cp.asnumpy(m.solve(C)); assert legal(q, n); e.append(max(tot(p, s) - w for p, s, w in zip(h, q, b)))
    OUT["scale"][nm] = [b.mean(), *e]; check(nm, e[1] <= max(1e-4 * abs(b).min(), 10 * e[0]), f"總分 {b.mean():.3g}，誤差 v7 {e[0]:.1e}、v8 {e[1]:.1e} ({e[1] / abs(b).min():.1e})")

print("== F 真實 P"); from prep import load, sinkhorn   # noqa: E402
def np_sinkhorn(l, tau):
    s = np.clip(l.astype(np.float64), -200, 200) / tau
    for _ in range(30):
        for ax in (1, 0): m = s.max(ax, keepdims=True); s = s - m - np.log(np.exp(s - m).sum(ax, keepdims=True))
    return np.exp(s)
Z = {b: [] for b in (None, 16)}; P64 = []; same = {None: [], 16: []}; tt = []
with ThreadPoolExecutor(12) as ex:
    for k in a.shards:
        d = load(k); tau = float(d["tau"]); C = cp.stack([-sinkhorn(cp.asarray(l), tau).T for l in d["logits"]]); free(); B, n, _ = C.shape; h = cp.asnumpy(C).astype(float); s = np.array(list(ex.map(lambda p: lsa(p)[1], h))); lb = [cert(p, q) for p, q in zip(h, s)]; free(); X = {}
        for bits in Z:
            x = X[bits] = cp.asnumpy(v8.solve(C, bits=bits)); free()
            for i in range(B):
                t = tot(h[i], x[i]); tt.append(-t); Z[bits].append([k, i, legal(x[i], n), t - tot(h[i], s[i]), t - lb[i]]); same[bits].append((x[i] == s[i]).mean())
        for i in g.choice(B, 3, replace=False):              # 完全不用 GPU 的 P
            p = -np_sinkhorn(d["logits"][i], tau).T; P64.append([k, int(i), abs(p - h[i]).max(), *[tot(p, X[b][i]) - opt(p) for b in Z]])
        print("  檔案", k, {b or 32: (sum(z[2] for z in Z[b] if z[0] == k), "%.1e" % max(abs(z[3]) for z in Z[b] if z[0] == k), "%.1e" % max(z[4] for z in Z[b] if z[0] == k)) for b in Z}, flush=True); del C; free()
print("   P 的總分 (最大化) 範圍 %.1f ~ %.1f" % (min(tt), max(tt)))
for b, z in Z.items():
    N = len(z); w, y = np.array([q[3] for q in z]), np.array([q[4] for q in z]); lim = 5e-6
    check(f"{b or 'f32'} 真實 P {N} 個", all(q[2] for q in z) and abs(w).max() < lim and y.max() < lim, f"合法 {sum(q[2] for q in z)}；對 SciPy 差 {w.min():.1e} ~ {w.max():.1e}；對偶下界差 最大 {y.max():.1e}；和 SciPy 相同的列 平均 {np.mean(same[b]):.4%}、完全相同的矩陣 {sum(q == 1 for q in same[b])}")
q = np.array([r[2:] for r in P64]); check(f"NumPy float64 重算的 P {len(q)} 個", q[:, 1:].max() < 5e-5, f"P 最大差 {q[:, 0].max():.1e}；總分差 f32 {q[:, 1].max():.1e}、16-bit {q[:, 2].max():.1e}")
OUT.update(real={str(b or 32): z for b, z in Z.items()}, p64=P64, bad=BAD); json.dump(OUT, open(os.path.join(HERE, "results", f"verify_v8{'_sm70' if a.v100 else ''}.json"), "w"), default=float)
print("失敗項目：", BAD or "無"); sys.exit(bool(BAD))
