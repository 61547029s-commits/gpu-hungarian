"""
v7 的正確性與速度。執行 (在 repo 根目錄)：
  python -W ignore v7_lsap_v2/compare_v7.py --name test [--ckpt ...]
在 H100 上也用同一個指令。結果存到 v7_lsap_v2/results/v7_<名稱>.json (不覆蓋)。
"""
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(os.path.dirname(HERE), "gpu_hungarian")]
import cupy as cp                                                # noqa: E402
from scipy.optimize import linear_sum_assignment as lsa          # noqa: E402
import hungarian_batch_v4 as v4                                  # noqa: E402
import hungarian_batch_v7 as v7                                  # noqa: E402
import run_v4                                                    # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--source", choices=["model", "file", "random"], default="random")
ap.add_argument("--input", default=""); ap.add_argument("--ckpt", default="")
ap.add_argument("--n", type=int, default=512); ap.add_argument("--scale", type=float, default=1.0)
ap.add_argument("--blocks", type=int, nargs="+", default=[1, 16, 64, 256, 1024])
ap.add_argument("--repeat", type=int, default=7); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
path = os.path.join(HERE, "results", f"v7_{a.name}.json")
if os.path.exists(path):
    sys.exit(f"{path} 已存在，請換一個 --name")
sync = cp.cuda.Device().synchronize
pool = ThreadPoolExecutor(os.cpu_count())
rng = np.random.default_rng(0)

# ---- 1. 特殊矩陣 ----
cases = {"隨機 512": rng.random((4, 512, 512)), "負值 200": rng.standard_normal((4, 200, 200)), "長方形 50x80": rng.random((4, 50, 80)),
         "長方形 300x700": rng.random((3, 300, 700)), "5x5": rng.random((3, 5, 5)), "1x1": rng.random((3, 1, 1)), "33x33": rng.random((3, 33, 33)),
         "整數同分": rng.integers(0, 3, (3, 512, 512)).astype(float), "全部相同": np.ones((2, 256, 256)), "全 0": np.zeros((2, 128, 128)),
         "1024": rng.random((2, 1024, 1024)), "數值差距大": np.exp(rng.standard_normal((3, 256, 256)) * 8), "每列大小不同": rng.random((3, 256, 256)) * 10.0 ** rng.integers(-6, 6, (3, 256, 1))}
bad = 0; runs = 0
for name, c in cases.items():
    for dt in (np.float32, np.float64):
        h = c.astype(dt); y64 = h.astype(np.float64); best = [y[lsa(y)].sum() for y in y64]; r = np.arange(c.shape[1])
        for bits in (None, 16):
            for kw in [dict(threads=T, order=o, prefetch=T == 128) for T in (32, 64, 128, 256) for o in (True, False)] + [{}]:
                x = cp.asnumpy(v7.solve(cp.asarray(h), bits=bits, **kw)); runs += 1
                for y, p, b in zip(y64, x, best):
                    mag = np.abs(y).max(1).sum()
                    lim = 1e-12 * mag if dt == np.float64 and bits is None else 3e-6 * mag + (0 if bits is None else (y.max(1) - y.min(1)).sum() / 65534 * 1.05)
                    if p.min() < 0 or len(np.unique(p)) != len(p) or y[r, p].sum() - b > lim:
                        bad += 1; print("  錯誤", name, dt.__name__, bits, kw, y[r, p].sum() - b, lim)
h = rng.random((4, 64, 64)); h[0, 3, :63] = np.nan; h[1, 5] = np.inf; h[2, :, 7] = np.nan
ok = []
for dt in (cp.float32, cp.float64):
    x = cp.asnumpy(v7.solve(cp.asarray(h, dt)))
    ok += [x[0, 3] == 63 and len(np.unique(x[0])) == 64, (x[1] == -1).all(), (x[2] == -1).all(), x[3].min() >= 0]
    x = cp.asnumpy(v7.solve(cp.asarray(h, dt), bits=16))
    ok += [(x[:3] == -1).all(), x[3].min() >= 0 and len(np.unique(x[3])) == 64]
special = bad == 0 and all(ok)
print(f"特殊矩陣 {len(cases)} 種、{runs} 次執行：{'全部通過' if bad == 0 else f'{bad} 個錯誤'}；NaN / inf：{'通過' if all(ok) else ok}")

# ---- 2. 模型的 P ----
C, desc = run_v4.load_costs(a)
cp.get_default_memory_pool().free_all_blocks()
if "torch" in sys.modules:
    sys.modules["torch"].cuda.empty_cache()
B, n, m = C.shape
print(f"來源：{desc}，{B} 個 {n}x{m}")
F32 = {"v4": v4.solve, "v7": v7.solve, "v7_u16": lambda c, **k: v7.solve(c, bits=16, **k)}
r = np.arange(n); acc = {}
for i in range(0, B, 64):
    host = cp.asnumpy(C[i:i + 64]).astype(np.float64)
    ref = [c[r, q].sum() for c, q in zip(host, pool.map(lambda c: lsa(c)[1], host))]
    for f, fn, dt in [(k, f, "f32") for k, f in F32.items()] + [(k, F32[k], "f64") for k in ("v4", "v7")]:
        d = acc.setdefault(f"{f} {dt}", {"valid": 0, "gap_max": 0.0, "steps": 0.0})
        st = cp.zeros(len(host), cp.uint64)
        x = cp.asnumpy(fn(C[i:i + 64] if dt == "f32" else C[i:i + 64].astype(cp.float64), steps=st))
        d["steps"] += float(st.astype(cp.float64).sum()) / n / B
        for c, p, s in zip(host, x, ref):
            if p.min() >= 0 and len(np.unique(p)) == n:
                d["valid"] += 1; d["gap_max"] = max(d["gap_max"], float(c[r, p].sum() - s))
for f, d in acc.items():
    print(f"  {f}: 合法 {d['valid']}/{B}，總分差最大 {d['gap_max']:.1e}，{d['steps']:.1f} 步/列")
res = {"source": desc, "special_cases_ok": bool(special), "accuracy": acc, "environment": run_v4.environment(), "bandwidth_per_sm": v7.bandwidth_per_sm(), "speed": []}
cp.get_default_memory_pool().free_all_blocks()
for dt in ("f32", "f64"):
    for b in a.blocks:
        if b > B or (dt == "f64" and b > 256):
            continue
        sub = C[:b] if dt == "f32" else C[:b].astype(cp.float64)
        fs = {k: (lambda f=f: f(sub)) for k, f in (F32.items() if dt == "f32" else [(k, F32[k]) for k in ("v4", "v7")])}
        if dt == "f32":
            fs["scipy_mt"] = lambda: list(pool.map(lambda c: lsa(c)[1], cp.asnumpy(sub)))
        rec = {k: [] for k in fs}; ks = list(fs)
        for q in range(a.repeat if dt == "f32" else 3):
            for k in ks[q % len(ks):] + ks[:q % len(ks)]:
                fs[k](); sync(); s = time.perf_counter(); fs[k](); sync(); rec[k].append((time.perf_counter() - s) * 1e3)
        d = {k: float(np.median(v)) for k, v in rec.items()}
        res["speed"].append({"dtype": dt, "blocks": b, **d, "raw": rec, "gpu_state": run_v4.gpu_state()})
        print(f"  {dt} B={b:<5}" + "  ".join(f"{k} {x:.1f} ({d['v4'] / x:.2f}x)" for k, x in d.items()), flush=True)
        del sub
        cp.get_default_memory_pool().free_all_blocks()
json.dump(res, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
print("已存到", path)
