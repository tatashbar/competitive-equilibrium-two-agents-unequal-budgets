"""Target implication in case II (s' <= 1/2): if hi_A < s' then lo_B <= beta* = s'/(1+s'-s).
(Mirror for case III by swapping agents.) Count violations over all neighbouring pairs with s' <= 1/2."""
import numpy as np, sys
from po import setup, pareto, lp_interval
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
sh = lambda r: r / (1 + r); n = prem = bad = 0; ex = []
for it in range(N):
    v1 = rng.random(m) ** rng.choice([1, 2, 3, 4]); v2 = rng.random(m) ** rng.choice([1, 2, 3, 4])
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2); iv = [lp_interval(B, u1, u2, k) for k in P]
    for i in range(len(P) - 1):
        k, k2 = P[i], P[i + 1]; a, s, ap, sp = u1[k], u2[k], u1[k2], u2[k2]
        if sp > 0.5: continue
        n += 1; hA = sh(iv[i][1]); lB = sh(iv[i + 1][0]); be = sp / (1 + sp - s)
        if hA < sp - 1e-9:
            prem += 1
            if lB > be + 1e-9: bad += 1; ex.append(tuple(round(float(x), 4) for x in (a, s, ap, sp, be, hA, lB)))
print('m', m, 'case II pairs', n, 'with hi_A < s\'', prem, 'violations', bad, ex[:4])
