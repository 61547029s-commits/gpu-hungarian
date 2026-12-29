"""
lsap_gpu 的正確性測試 (對照 SciPy)。  python v7_lsap_v2/test_lsap_gpu.py [重複次數]
每個答案檢查三件事：配對合法、總成本和 SciPy 相同 (容許捨入誤差)、整數對偶變數證明是最佳解。
"""
import importlib, os, sys, time
import numpy as np, cupy as cp
from scipy.optimize import linear_sum_assignment as lsa
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
gpu = importlib.import_module(os.environ.get("LSAP", "lsap_gpu")).linear_sum_assignment   # LSAP=lsap_gpu_v2 可改測 v2
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
fails = runs = 0


def check(name, c, maximize=False, gap_ok=None, **kw):
    global fails, runs
    runs += 1; info = {}
    try:
        r, x = lsa(c, maximize); e1 = None
    except ValueError as ex:
        e1 = str(ex)
    try:
        a, b = gpu(c, maximize, info=info, cpu_below=0, **kw); e2 = None
    except ValueError as ex:
        e2 = str(ex)
    if e1 or e2:
        ok = e1 == e2; msg = f"SciPy: {e1} / GPU: {e2}"
    else:
        k = min(c.shape); f = np.asarray(c, np.float64)
        d = f[a, b].sum() - f[r, x].sum(); d = -d if maximize else d
        fin = np.isfinite(f); mag = np.abs(f[fin]).max() if fin.any() else 0
        ok = len(a) == k and len(set(a)) == k and len(set(b)) == k and (k == 0 or (np.diff(a) > 0).all() or k == 1) and a.dtype == r.dtype and b.dtype == x.dtype
        ok = ok and np.isfinite(f[a, b]).all() and abs(d) <= (k * mag * 1e-15 * 4 if gap_ok is None else gap_ok)
        if "U" in info:                                          # C - U - V >= 0、配對處 = 0、沒用到的欄 V = 0
            C, U, V = info["C"], info["U"], info["V"]; R = C - U[:, None] - V[None]
            aa, bb = (b, a) if f.shape[0] > f.shape[1] else (a, b)
            free = cp.ones(C.shape[1], bool); free[cp.asarray(bb)] = False
            ok = ok and int(R.min()) >= 0 and int(cp.abs(R[cp.asarray(aa), cp.asarray(bb)]).max()) == 0 and int(cp.abs(V[free]).sum()) == 0
        msg = f"差 {d:.2e}"
    if not ok:
        fails += 1; print("  錯誤", name, c.shape, c.dtype, msg, flush=True)


g = np.random.default_rng(1)
print("測試模組：", gpu.__module__); print("1. 形狀、型別、特殊值")
for n, m in [(1, 1), (2, 2), (1, 7), (7, 1), (3, 3), (31, 31), (33, 33), (64, 64), (65, 65), (100, 257), (257, 100), (255, 255), (257, 257), (500, 1500), (1500, 500), (1000, 1001), (1025, 1025), (0, 5), (5, 0), (0, 0)]:
    for mx in (False, True):
        check("均勻", g.random((n, m)), mx); check("整數", g.integers(-5, 5, (n, m)), mx); check("float32", g.standard_normal((n, m)).astype(np.float32), mx)
for n in (40, 300, 700):
    check("全部相同", np.full((n, n), 3.5)); check("全 0", np.zeros((n, n))); check("bool", g.random((n, n)) < .01); check("uint8", g.integers(0, 255, (n, n)).astype(np.uint8))
    check("0/1 整數最大化", g.integers(0, 2, (n, n)), True); check("差距大", np.exp(g.standard_normal((n, n)) * 8)); check("很大的值", g.random((n, n)) * 1e300); check("超過 double 範圍", (g.random((n, n)) - .5) * 3.4e308, gap_ok=1e294 * n)
    check("很小的值", g.random((n, n)) * 1e-300); check("大偏移", g.random((n, n)) + 1e9); check("大整數", g.integers(0, 2 ** 50, (n, n)))
    check("乘積", np.outer(np.arange(n), np.arange(n))); check("低秩", g.random((n, 2)) @ g.random((2, n))); check("單位矩陣", np.eye(n)); check("帶狀", np.abs(np.subtract.outer(np.arange(n), np.arange(n))).astype(float))
    for p in (.5, .9, .97, .99):
        c = g.random((n, n)); c[g.random((n, n)) < p] = np.inf; check(f"inf {p}", c); check(f"inf {p} 長方形", c[:n // 2])
        q = c.copy(); q[np.arange(n), g.permutation(n)] = 5.; check(f"inf {p} 保證有解", q); check("-inf 最大化", -q, True)
    c = g.random((n, n)); c[3] = np.inf; check("整列 inf", c); c = g.random((n, n)); c[:, 3] = np.inf; check("整欄 inf", c); check("全 inf", np.full((n, n), np.inf))
    c = g.random((n, n)); c[:10, 9:] = np.inf; check("10 列只能選 9 欄", c); c = g.random((n, n)); c[1, 2] = np.nan; check("NaN", c); c = g.random((n, n)); c[1, 2] = -np.inf; check("-inf", c)
print(f"   {runs} 次，{fails} 個錯誤")
f0, r0 = fails, runs
print("2. 重複執行 (非同步，每次順序都不同)")
N = int(sys.argv[1]) if len(sys.argv) > 1 else 40; t = time.time()
for q in range(N):
    n = int(g.integers(64, 1200)); a, b = g.random((n, 2)), g.random((n, 2)); kw = dict(workers=int(g.integers(1, 200)), tail=float(g.choice([0, .1, .5])), ratio=float(g.choice([3, 7, 50])), rounds0=int(g.choice([0, 1, 40])))
    check("2D", np.sqrt(((a[:, None] - b[None]) ** 2).sum(2)), **kw); check("均勻", g.random((n, n)), **kw); check("整數 強制 scaling", g.integers(0, 50, (n, n)), scaling=True, **kw); check("長方形", g.random((n, n + int(g.integers(1, 300)))), **kw)
    c = g.random((n, n)); c[g.random((n, n)) < .98] = np.inf; check("稀疏", c, scaling=True, **kw)
print(f"   {runs - r0} 次，{fails - f0} 個錯誤，{time.time() - t:.0f} 秒")
r0, f0 = runs, fails
for n in (2000, 3001, 4500):
    a, b = g.random((n, 2)), g.random((n, 2)); d = np.sqrt(((a[:, None] - b[None]) ** 2).sum(2))
    check("大 2D", d); check("大 整數", g.integers(0, 1000, (n, n))); check("大 長方形", d[:, :n // 2]); check("大 均勻 最大化", g.random((n, n)), True); check("大 float32", d.astype(np.float32))
print(f"3. 大矩陣：{runs - r0} 次，{fails - f0} 個錯誤")
r0, f0 = runs, fails
c = g.random((6, 90, 70)); a, b = gpu(c)
for q in range(6):
    runs += 1; r, x = lsa(c[q]); fails += not (abs(c[q][a[q], b[q]].sum() - c[q][r, x].sum()) < 1e-12)
a, b = gpu(cp.asarray(c[0])); runs += 1; fails += not (isinstance(a, cp.ndarray) and isinstance(b, cp.ndarray))
print(f"4. 批次與 cupy 輸入：{runs - r0} 次，{fails - f0} 個錯誤\n總共 {runs} 次，{'全部通過' if not fails else f'{fails} 個錯誤'}")
sys.exit(fails > 0)
