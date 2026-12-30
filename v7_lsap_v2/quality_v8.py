"""
重建品質：照論文流程 logits -> Sinkhorn -> P -> Hungarian -> V[j] = x_cand[assign[j]]，和真實值 gt 比 PSNR。
比較 SciPy (float64)、v7、v8 (float32 / 16-bit)。PSNR_L 的定義同 data 內的 benchmark_hungarian.py。
  python quality_v8.py        結果：results/quality_v8.json
"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, cupy as cp                                          # noqa: E402
from concurrent.futures import ThreadPoolExecutor                       # noqa: E402
from scipy.optimize import linear_sum_assignment as lsa                 # noqa: E402
import hungarian_batch_v7 as v7, hungarian_batch_v8 as v8               # noqa: E402
from prep import load, sinkhorn                                         # noqa: E402
TH, DR = 0.00717324, 0.525998
psnr = lambda mse: 20 * np.log10(DR) - 10 * np.log10(mse)
g = np.random.default_rng(0); SE, big, dif = {}, [], {}
with ThreadPoolExecutor(12) as ex:
    for k in range(10):
        d = load(k); tau = float(d["tau"]); C = cp.stack([-sinkhorn(cp.asarray(l), tau).T for l in d["logits"]]); cp.get_default_memory_pool().free_all_blocks(); h = cp.asnumpy(C).astype(float); B, n, _ = h.shape
        gt, x = d["gt"].astype(float).reshape(B, n), d["x_cand"].astype(float).reshape(B, n)
        A = {"SciPy float64": np.array(list(ex.map(lambda p: lsa(p)[1], h)))}
        for nm, m in (("v7", v7), ("v8", v8)):
            for b in (None, 16): A[f"{nm} {'16-bit' if b else 'float32'}"] = cp.asnumpy(m.solve(C, bits=b))
        A["正確排列 gt_assign"] = d["gt_assign"]; A["隨機排列"] = np.array([g.permutation(n) for _ in range(B)])
        R = {q: np.take_along_axis(x, a.astype(np.int64), 1) for q, a in A.items()}
        for q, r in R.items():
            SE.setdefault(q, []).append(((r - gt) ** 2).mean(1)); dif.setdefault(q, []).append([(abs(r - R["SciPy float64"])).max(1), (r != R["SciPy float64"]).mean(1), ((r - R["SciPy float64"]) ** 2).mean(1)])
        big.append(gt.max(1) - gt.min(1) >= TH); print(k, flush=True); del C, h; cp.get_default_memory_pool().free_all_blocks()
big = np.concatenate(big); SE = {q: np.concatenate(v) for q, v in SE.items()}; dif = {q: np.concatenate(v, 1) for q, v in dif.items()}; ref = SE["SciPy float64"]; out = {}
print(f"變化大的區塊 {big.sum()} / {len(big)}")
for q, e in SE.items():
    a, c = psnr(e[big].mean()), psnr(e.mean()); pb = psnr(e[big]) - psnr(ref[big]); D = dif[q]
    out[q] = dict(psnr_L=a, psnr_all=c, diff_L=a - psnr(ref[big].mean()), block_min=pb.min(), block_max=pb.max(), changed=D[1].mean(), same_blocks=int((D[1] == 0).sum()), vs_scipy_dB=float(psnr(max(D[2][big].mean(), 1e-30))))
    print(f"{q:18s} PSNR_L {a:.4f} dB (和 SciPy 差 {a - psnr(ref[big].mean()):+.4f})  全部區塊 {c:.4f} | 單一區塊的差 {pb.min():+.3f} ~ {pb.max():+.3f} dB | 數值不同的格子 {D[1].mean():.3%} | 和 SciPy 重建結果互比 {out[q]['vs_scipy_dB']:.1f} dB")
json.dump(out, open(os.path.join(HERE, "results", "quality_v8.json"), "w"), indent=1, default=float, ensure_ascii=False)
