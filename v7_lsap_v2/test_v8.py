"""
hungarian_batch_v8 的測試。
  python test_v8.py                     合成矩陣的正確性 (對照 SciPy)
  python test_v8.py --real              1000 個真實 P：和 SciPy 比總分，並和 v7 比時間 (每批 100 個，兩者順序隨機)
  python test_v8.py --v100 [--real]     強制用 V100 架構 (compute_70) 編譯
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
ap = argparse.ArgumentParser(); ap.add_argument("--real", action="store_true"); ap.add_argument("--v100", action="store_true"); ap.add_argument("--shards", type=int, nargs="*", default=range(10)); ap.add_argument("--name", default="")
a = ap.parse_args()
if a.v100:
    import v100_emulate as E; E.compiler._get_arch = lambda: "70"       # 要在載入 cupy 之前 (會改用 PTX 編譯)
import numpy as np, cupy as cp                                          # noqa: E402
from concurrent.futures import ThreadPoolExecutor                       # noqa: E402
from scipy.optimize import linear_sum_assignment as lsa                 # noqa: E402
import hungarian_batch_v7 as v7, hungarian_batch_v7_v100 as w7, hungarian_batch_v8 as v8   # noqa: E402
old = w7 if a.v100 else v7
sync = cp.cuda.Device().synchronize; free = cp.get_default_memory_pool().free_all_blocks


def total(h, x):
    return np.array([p[np.arange(len(q)), q].sum() for p, q in zip(h, x)])


def synthetic():
    g = np.random.default_rng(0); bad = N = 0; worst = {}
    def kinds(B, n):
        r, s = g.random((B, n, 1)), g.random((B, 1, n)); U, W = g.standard_normal((B, n, 4)), g.standard_normal((B, n, 4)); L = U @ W.transpose(0, 2, 1); q = np.exp(L - L.max(2, keepdims=True))
        yield "均勻", g.random((B, n, n)); yield "負值與大尺度", -1e5 * g.random((B, n, n)); yield "很小的值", 1e-8 * g.random((B, n, n)); yield "整數 0~9 (大量同分)", g.integers(0, 10, (B, n, n)).astype(float)
        yield "全部相同", np.full((B, n, n), 3.0); yield "全部是 0", np.zeros((B, n, n)); yield "|r-s| (一維)", abs(r - s); yield "r*s", r * s; yield "低秩", L; yield "低秩 softmax", -q / q.sum(2, keepdims=True)
        yield "重複的列", np.repeat(g.random((B, 1, n)), n, 1) + 1e-3 * g.random((B, n, n)); d = g.random((B, n, n)) * .1 + 1; d[:, np.arange(n), g.permutation(n)] = 0; yield "一組明顯最佳", d
        d = g.random((B, n, n)); d[:, : n // 2] *= 1000; yield "列的尺度差很多", d; d = g.standard_cauchy((B, n, n)); yield "極端值 (Cauchy)", np.clip(d, -1e6, 1e6); d = g.random((B, n, n)); d[g.random(d.shape) < .5] = np.inf; yield "一半不可配對 (inf)", d
    for n in (200, 256, 257, 300, 512, 777, 1024, 1728, 2048):
        B = 3 if n > 1000 else 4
        for nm, d in kinds(B, n):
            c = d.astype(np.float32); h = c.astype(np.float64); inf = not np.isfinite(h).all(); h2 = np.where(np.isfinite(h), h, 1e12)
            best = np.array([p[lsa(p)].sum() for p in h2]); scale = np.abs(np.where(np.isfinite(h), h, 0)).max() or 1.0
            for bits in (None, 16):
                x = cp.asnumpy(v8.solve(cp.asarray(c), bits=bits, warm=True)); N += B
                if inf and bits == 16:
                    ok = (x == -1).all(); gap = 0.0
                else:
                    ok = (np.sort(x, 1) == np.arange(n)).all(); ref = cp.asnumpy(old.solve(cp.asarray(c), bits=bits))
                    gap = (total(h2, x) - best).max() / scale / n if ok else np.inf; gref = (total(h2, ref) - best).max() / scale / n
                    ok = ok and gap <= max(5 * gref, 1e-6 if bits is None else 3e-5)   # 每列平均相對誤差：不比 v7 差很多
                worst[bits] = max(worst.get(bits, 0), gap)
                if not ok:
                    bad += B; print("失敗", n, nm, bits, gap, flush=True)
        free()
    c = g.random((2, 300, 300)).astype(np.float32); c[1, 5] = np.nan; x = cp.asnumpy(v8.solve(cp.asarray(c), warm=True)); N += 2
    if not ((np.sort(x[0]) == np.arange(300)).all() and (x[1] == -1).any()): bad += 1; print("失敗 NaN")
    c = cp.asarray(g.random((2, 300, 400)).astype(np.float32)); N += 2                        # 長方形 -> v7
    if not (v8.solve(c) == old.solve(c)).all(): bad += 1; print("失敗 長方形")
    print(f"合成矩陣 {N} 個，錯誤 {bad} 個；每列平均相對誤差最大 float32 {worst[None]:.1e}、16-bit {worst[16]:.1e}"); return bad


def real():
    from prep import load, sinkhorn
    F = {f"{nm} {b or 'f32'}": (lambda c, s=None, m=m, b=b: m.solve(c, bits=b, steps=s)) for nm, m in (("v7", old), ("v8", v8)) for b in (None, 16)}; R = []; g = np.random.default_rng(0)
    with ThreadPoolExecutor(12) as ex:
        for k in a.shards:
            d = load(k); tau = float(d["tau"]); C = cp.stack([-sinkhorn(cp.asarray(l), tau).T for l in d["logits"]]); free(); B, n, _ = C.shape; h = cp.asnumpy(C).astype(np.float64)
            best = np.array(list(ex.map(lambda p: p[lsa(p)].sum(), h))); T = {q: [] for q in F}; r = {"shard": k, "n": B}
            for q, f in F.items(): f(C)                                                          # 暖身
            for _ in range(3):
                for q in g.permutation(list(F)): sync(); t = time.perf_counter(); F[q](C); sync(); T[q].append((time.perf_counter() - t) * 1e3 / B)
            for q, f in F.items():
                s = cp.zeros(B, cp.uint64); x = cp.asnumpy(f(C, s)); s = s.get() / n
                r[q] = {"ms": float(np.median(T[q])), "legal": int((np.sort(x, 1) == np.arange(n)).all(1).sum()), "gap": float((total(h, x) - best).max()), "steps": float(s.mean()), "steps_max": float(s.max())}
            R.append(r); print(k, {q: (round(r[q]["ms"], 2), r[q]["legal"], f"{r[q]['gap']:.1e}", round(r[q]["steps"], 1), round(r[q]["steps_max"], 1)) for q in F}, flush=True); del C; free()
    print("合計", sum(r["n"] for r in R), "個"); bad = 0
    for q in F:
        z = {"ms": np.mean([r[q]["ms"] for r in R]), "合法": sum(r[q]["legal"] for r in R), "總分最大差": max(r[q]["gap"] for r in R), "步/列": np.mean([r[q]["steps"] for r in R]), "最難的": max(r[q]["steps_max"] for r in R)}; bad += sum(r["n"] for r in R) - z["合法"]; print(q, z)
    json.dump(R, open(os.path.join(HERE, "results", f"v8_real_P{'_sm70' if a.v100 else ''}{a.name}.json"), "w"), indent=1); return bad


sys.exit(1 if (real() if a.real else synthetic()) else 0)
