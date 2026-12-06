"""Market on the failing weight vector: v2 = w + [t]; v1 = v2 on the bad set X and on e, small elsewhere (with jitter)."""
import numpy as np, sys
from po import setup, pareto, lp_interval, gaps
sh = lambda r: r / (1 + r)
w, t, X = [12, 3, 27, 9, 38, 22, 38, 31], 136, (1, 2, 4, 6, 7)
rng = np.random.default_rng(int(sys.argv[1])); res = []
for it in range(int(sys.argv[2])):
    v2 = np.array(w + [t], float) + rng.random(9) * 1e-4
    v1 = np.array([(w[j] if j in X else rng.uniform(0.1, 3) * (1 if it % 2 else w[j] / 10)) for j in range(8)] + [t], float)
    v1 = v1 * (1 + rng.uniform(-0.02, 0.02, 9)); v1[8] = v1[list(X)].sum() * rng.uniform(0.97, 0.999)
    _, v1n, v2n, B, u1, u2 = setup(v1, v2)
    P = pareto(u1, u2); iv = [lp_interval(B, u1, u2, k) for k in P]
    for i in range(len(P) - 1):
        S, Sp = B[P[i]], B[P[i + 1]]
        if Sp.sum() == 1 and Sp[8] == 1 and S[8] == 0:
            hA = sh(iv[i][1]) if iv[i] else None; lB = sh(iv[i + 1][0]) if iv[i + 1] else None
            g = [(round(sh(a), 4), round(sh(b), 4)) for a, b in gaps([x for x in iv if x])]
            res.append((it, S.astype(int).tolist(), hA and round(hA, 5), lB and round(lB, 5), g))
for r in res: print(r)
