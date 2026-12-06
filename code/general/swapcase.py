"""Do disjunction failures (lo_B > v1(S) and hi_A < v2(S')) only occur when the neighbours swap bundles (S' = M minus S)?
Also: in swap pairs, is the touch always exactly at 1/2?"""
import numpy as np, sys, collections
from fractions import Fraction as Fr
from po import setup, pareto, lp_interval
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); st = collections.Counter()
sh = lambda r: r / (1 + r)
for it in range(N):
    p = rng.choice([1, 2, 3]); v1 = rng.random(m) ** p; v2 = rng.random(m) ** p
    _, _, _, B, u1, u2 = setup(v1, v2); P = pareto(u1, u2); nb = len(B); iv = [lp_interval(B, u1, u2, k) for k in P]
    for i in range(len(P) - 1):
        kA, kB = P[i], P[i + 1]; swap = (kB == nb - 1 - kA); hA, lB = sh(iv[i][1]), sh(iv[i + 1][0])
        fail = lB > u1[kA] + 1e-9 and hA < u2[kB] - 1e-9
        st['swap pairs'] += swap
        if swap: st[f'swap: hi_A={Fr(hA).limit_denominator(99)} lo_B={Fr(lB).limit_denominator(99)}'] += 1
        if fail: st['fail & swap' if swap else 'fail & NOT swap'] += 1
        if fail and not swap: print('  non-swap failure: hi_A', Fr(hA).limit_denominator(99), 'lo_B', Fr(lB).limit_denominator(99), 'S', B[kA].astype(int), "S'", B[kB].astype(int), 'v1', np.round(v1 / v1.sum(), 4), 'v2', np.round(v2 / v2.sum(), 4))
print(m, dict(st))
