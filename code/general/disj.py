"""Disjunction test for neighbours A < B (shares): lo_B <= v1(S) OR hi_A >= v2(S').
Either one gives overlap, since A's range contains v1(S) and B's range contains v2(S') (value prices)."""
import numpy as np, sys, collections
from po import setup, pareto, lp_interval
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); st = collections.Counter()
sh = lambda r: r / (1 + r); e = 1e-9
for it in range(N):
    p = rng.choice([1, 2, 3]); v1 = rng.random(m) ** p; v2 = rng.random(m) ** p
    _, _, _, B, u1, u2 = setup(v1, v2); P = pareto(u1, u2); iv = [lp_interval(B, u1, u2, k) for k in P]
    for i in range(len(P) - 1):
        a, s2p = u1[P[i]], u2[P[i + 1]]; hA, lB = sh(iv[i][1]), sh(iv[i + 1][0]); st['pairs'] += 1
        L = lB <= a + e; R = hA >= s2p - e
        st['lo_B<=a'] += L; st["hi_A>=v2(S')"] += R
        if not (L or R): st['BOTH FAIL'] += 1; print('  both fail: a=%.4f v2S\'=%.4f hi_A=%.4f lo_B=%.4f' % (a, s2p, hA, lB))
print(m, dict(st))
