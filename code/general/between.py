"""Search for an explicit share q with lo_B <= q <= hi_A for every neighbouring pair A < B (b = r/(1+r) units)."""
import numpy as np, sys, collections
from po import setup, pareto, lp_interval
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); st = collections.Counter()
sh = lambda r: r / (1 + r); e = 1e-9
for it in range(N):
    v1 = rng.random(m) ** 2; v2 = rng.random(m) ** 2
    _, _, _, B, u1, u2 = setup(v1, v2); P = pareto(u1, u2)
    iv = [lp_interval(B, u1, u2, k) for k in P]
    for i in range(len(P) - 1):
        kA, kB = P[i], P[i + 1]; a, a2 = u1[kA], u1[kB]; s2, s2p = u2[kA], u2[kB]   # s2 = v2(S) = 1-c
        hA, lB = sh(iv[i][1]), sh(iv[i + 1][0]); st['pairs'] += 1
        q = {'a': a, "a'": a2, 'v2(S)': s2, "v2(S')": s2p, 'max(a,v2S)': max(a, s2), "min(a',v2S')": min(a2, s2p),
             'min(a,v2S)': min(a, s2), "max(a',v2S')": max(a2, s2p), "mid": (max(a, s2) + min(a2, s2p)) / 2,
             'a*v2S/(..)': None}
        for k, x in q.items():
            if x is None: continue
            if not (lB <= x + e and x <= hA + e): st['fails ' + k] += 1
print(m, dict(st))
