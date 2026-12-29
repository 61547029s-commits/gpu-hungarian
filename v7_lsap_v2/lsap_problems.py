import numpy as np
def make(kind,n,seed=0):
    g=np.random.default_rng(seed)
    if kind=="均勻": return g.random((n,n))
    if kind=="整數1-100": return g.integers(1,101,(n,n)).astype(float)
    if kind=="2D距離": a,b=g.random((n,2)),g.random((n,2)); return np.sqrt(((a[:,None]-b[None])**2).sum(2))
    if kind=="高維距離": a,b=g.standard_normal((n,64)),g.standard_normal((n,64)); return np.sqrt(np.maximum((a**2).sum(1)[:,None]+(b**2).sum(1)[None]-2*a@b.T,0))
    if kind=="機率P":
        a,b=g.random((n,3)),g.random((n,3)); s=-((a[:,None]-b[None])**2).sum(2)*30+g.standard_normal((n,n))*.5
        K=np.exp(s-s.max()); y=np.ones(n)
        for _ in range(20): x=1/(K@y); y=1/(K.T@x)
        return -(x[:,None]*K*y)
    if kind=="乘積": i=np.arange(1,n+1.); return np.outer(i,i)/n
KINDS=("均勻","整數1-100","2D距離","高維距離","機率P","乘積")
