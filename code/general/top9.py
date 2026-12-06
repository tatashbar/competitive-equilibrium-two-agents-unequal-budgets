"""Top case, explicit bounds: Rmin <= min((1-a')/a, 1+(1-s'-s)/s'); QB >= max((1-a')/a', (1-s')/s'). How often does
explicit-min <= explicit-max settle it, and in the rest what are Rmin, QB?"""
import numpy as np, sys, collections, itertools
from scipy.optimize import linprog
from po import setup, pareto
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); c = collections.Counter(); ex = []
for it in range(N):
    v1 = rng.random(m) ** rng.choice([1, 2, 3, 4]); v2 = rng.random(m) ** rng.choice([1, 2, 3, 4])
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2)
    for i in range(len(P) - 1):
        k, k2 = P[i], P[i + 1]; S, Sp = B[k], B[k2]
        if not (Sp.sum() == 1 and (S * Sp).sum() == 0): continue
        a, s, ap, sp = u1[k], u2[k], u1[k2], u2[k2]; e = int(np.argmax(Sp))
        if any(v2[j] >= sp for j in range(m) if j != e) or sp > .5: continue
        rA = min((1 - ap) / a, 1 + (1 - sp - s) / sp); qB = max((1 - ap) / ap, (1 - sp) / sp)
        c['top'] += 1; ok = rA <= qB + 1e-12; c['explicit settles'] += ok
        c['(1-a\')/a <= (1-s\')/s\''] += (1 - ap) / a <= (1 - sp) / sp + 1e-12
        if not ok and len(ex) < 5: ex.append(tuple(round(x, 4) for x in (a, s, ap, sp, rA, qB)))
print('m', m, dict(c), ex)
