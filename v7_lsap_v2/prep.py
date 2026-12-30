"""讀取 Tangaroa 的分數資料並照論文流程算 P。資料不在這個 repo：位置用環境變數 TANGAROA_DIR 指定 (預設 data/tangaroa_logits)"""
import io, lzma, os
import numpy as np, cupy as cp
DD = os.environ.get("TANGAROA_DIR", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "tangaroa_logits"))


def load(k):
    z = np.load(io.BytesIO(lzma.open(os.path.join(DD, f"shard_{k:02d}.bs.npz.xz")).read()), allow_pickle=False); d = {x: z[x] for x in z.files}
    n, K = int(d["n"]), int(d["K"]); d["logits"] = np.ascontiguousarray(d.pop("logits_bs").T).view(np.float32).reshape(n, K, K); return d


def lse(x, ax):
    q = x.max(ax, keepdims=True); return q + cp.log(cp.exp(x - q).sum(ax, keepdims=True))


def sinkhorn(l, tau):                                             # l[候選, 位置]
    s = cp.clip(l, -200, 200) / tau
    for _ in range(30): s = s - lse(s, 1); s = s - lse(s, 0)
    return cp.exp(s)
