"""Pairs where B's range starts above max(a, v2(S)) (the top of what value prices give A). Shape and margins."""
import numpy as np, sys, collections
from po import setup, pareto, lp_interval
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); st = collections.Counter()
sh = lambda r: r / (1 + r)
for it in range(N):
    v1 = rng.random(m) ** 2; v2 = rng.random(m) ** 2
    _, _, _, B, u1, u2 = setup(v1, v2); P = pareto(u1, u2)
    iv = [lp_interval(B, u1, u2, k) for k in P]
    for i in range(len(P) - 1):
        kA, kB = P[i], P[i + 1]; a, a2, s2, s2p = u1[kA], u1[kB], u2[kA], u2[kB]
        hA, lB = sh(iv[i][1]), sh(iv[i + 1][0]); st['pairs'] += 1
        top = max(a, s2); bot = min(a2, s2p)
        if lB > top + 1e-9:
            X = int(((B[kB] - B[kA]) > 0).sum()); Y = int(((B[kA] - B[kB]) > 0).sum())
            st[f'exc shape {X},{Y}'] += 1; st['exc window ' + ('nonempty' if top < bot else 'empty')] += 1
            st['exc: hi_A > top'] += hA > top + 1e-9
            if st['printed'] < 6:
                st['printed'] += 1
                print(f'  a={a:.4f} v2S={s2:.4f} | a\'={a2:.4f} v2S\'={s2p:.4f} | hi_A={hA:.4f} lo_B={lB:.4f}  shape ({X},{Y})')
print(m, dict(st))
