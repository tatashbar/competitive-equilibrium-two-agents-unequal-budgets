"""Case II: explicit points known to be in A's range: a, s, s'/(1+s'-s) (and everything between a and s).
Explicit points in B's range: a', s', a'/(1+a'-a). Overlap is certified if B's true range contains an A-point or A's
true range contains a B-point. Count failures of this test."""
import numpy as np, sys
from po import setup, pareto, lp_interval
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
sh = lambda r: r / (1 + r); cnt = fail = 0; ex = []
for it in range(N):
    v1 = rng.random(m) ** rng.choice([1, 2, 3, 4]); v2 = rng.random(m) ** rng.choice([1, 2, 3, 4])
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2); iv = [lp_interval(B, u1, u2, k) for k in P]
    for i in range(len(P) - 1):
        k, k2 = P[i], P[i + 1]; a, s, ap, sp = u1[k], u2[k], u1[k2], u2[k2]
        if sp > 0.5: continue
        cnt += 1; hA = sh(iv[i][1]); lB = sh(iv[i + 1][0])
        Apts = [max(a, s), sp / (1 + sp - s)]; Bpts = [min(ap, sp), ap / (1 + ap - a)]
        if not (lB <= max(Apts) + 1e-9 or hA >= min(Bpts) - 1e-9):
            fail += 1; ex.append(tuple(round(float(x), 4) for x in (a, s, ap, sp, hA, lB, max(Apts), min(Bpts))))
print('m', m, 'case II', cnt, 'explicit-point test fails', fail, ex[:5])
