"""Show joint switching prices for adjacent splits (minimal total price with p(T) = 1)."""
import numpy as np, sys
from scipy.optimize import linprog
from po import *
from joint import rows
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); shown = 0
for n in range(N):
    sd = rng.choice([0.6, 1.2, 2.0])
    _, v1, v2, B, u1, u2 = setup(np.exp(rng.normal(0, sd, m)), np.exp(rng.normal(0, sd, m)))
    po = pareto(u1, u2); nb = len(B)
    for ka, kb in zip(po, po[1:]):
        S, S2 = B[ka].astype(bool), B[kb].astype(bool); X = ~S & S2; Y = S & ~S2
        if X.sum() + Y.sum() < 3: continue
        A1, b1 = rows(B, u1, u2, ka, m); A2, b2 = rows(B, u1, u2, kb, m)
        c = np.r_[np.ones(m), 0]
        rs = linprog(c, A_ub=np.array(A1 + A2, float), b_ub=np.array(b1 + b2, float), bounds=[(0, None)] * (m + 1), method='highs')
        p = rs.x[:m]; r = rs.x[m]
        print(f'--- a={u1[ka]:.3f}->{u1[kb]:.3f}, c={u2[nb-1-ka]:.3f}->{u2[nb-1-kb]:.3f}, r={r:.4f}')
        for i in np.argsort(-v1 / v2):
            tag = 'X' if X[i] else 'Y' if Y[i] else ('S' if S[i] else 'T')
            print(f'   {tag} v1={v1[i]:.3f} v2={v2[i]:.3f} p={p[i]:.4f}')
        shown += 1
        if shown >= 5: sys.exit()
