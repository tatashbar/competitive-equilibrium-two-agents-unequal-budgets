"""Single-new-good neighbours: S' = {e}, e not in S (agent 1 trades all of S for one good e). In case II (s' <= 1/2),
check whether A is an equilibrium at s' = v2(e) (hi_A >= s') and at 1/2, and whether hi_A >= min(a', s')."""
import numpy as np, sys, collections
from po import setup, pareto, lp_interval
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
sh = lambda r: r / (1 + r); c = collections.Counter(); ex = []
for it in range(N):
    v1 = rng.random(m) ** rng.choice([1, 2, 3, 4]); v2 = rng.random(m) ** rng.choice([1, 2, 3, 4])
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2); iv = [lp_interval(B, u1, u2, k) for k in P]
    for i in range(len(P) - 1):
        k, k2 = P[i], P[i + 1]; S, Sp = B[k], B[k2]
        if not (Sp.sum() == 1 and (S * Sp).sum() == 0): continue
        a, s, ap, sp = u1[k], u2[k], u1[k2], u2[k2]
        if sp > 0.5: continue
        c['single, case II'] += 1; hA = sh(iv[i][1]); lB = sh(iv[i + 1][0])
        c['hiA>=s\''] += hA >= sp - 1e-9; c['hiA>=1/2'] += hA >= 0.5 - 1e-9
        if hA < sp - 1e-9 and len(ex) < 4: ex.append(tuple(round(float(x), 4) for x in (a, s, ap, sp, hA, lB)))
print('m', m, dict(c), ex)
