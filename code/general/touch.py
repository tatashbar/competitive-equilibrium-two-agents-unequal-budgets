"""Where do neighbouring ranges merely touch (hi_A == lo_B)? Collect the touching budget shares."""
import numpy as np, sys, collections
from fractions import Fraction as Fr
from po import setup, pareto, lp_interval
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); st = collections.Counter()
sh = lambda r: r / (1 + r)
for it in range(N):
    v1 = rng.random(m) ** 2; v2 = rng.random(m) ** 2
    _, _, _, B, u1, u2 = setup(v1, v2); P = pareto(u1, u2); iv = [lp_interval(B, u1, u2, k) for k in P]
    for i in range(len(P) - 1):
        h, l = sh(iv[i][1]), sh(iv[i + 1][0])
        if abs(h - l) < 1e-7: st[str(Fr(h).limit_denominator(50))] += 1
print(m, dict(st))
