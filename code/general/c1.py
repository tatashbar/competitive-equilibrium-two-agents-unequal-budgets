"""Decoupled conjecture. For neighbouring Pareto splits A < B (shares b = r/(1+r)):
 C1: hi_A >= min(a', v2(S'), 1/2)      C2: lo_B <= max(a, v2(S), 1/2)
Together they imply overlap, touching only at 1/2. C2 is C1 for the mirrored market (swap agents)."""
import numpy as np, sys, collections
from po import setup, pareto, lp_interval
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); st = collections.Counter()
sh = lambda r: r / (1 + r); e = 1e-9
for it in range(N):
    p = rng.choice([1, 2, 3]); v1 = rng.random(m) ** p; v2 = rng.random(m) ** p
    _, _, _, B, u1, u2 = setup(v1, v2); P = pareto(u1, u2); iv = [lp_interval(B, u1, u2, k) for k in P]
    for i in range(len(P) - 1):
        kA, kB = P[i], P[i + 1]; a, a2, s, s2 = u1[kA], u1[kB], u2[kA], u2[kB]
        hA, lB = sh(iv[i][1]), sh(iv[i + 1][0]); st['pairs'] += 1
        if hA < min(a2, s2, .5) - e: st['C1 fails'] += 1; print('C1', a, s, a2, s2, hA)
        if lB > max(a, s, .5) + e: st['C2 fails'] += 1; print('C2', a, s, a2, s2, lB)
        if hA < min(a2, s2) - e: st['(hi_A < min(a\',v2S\'))'] += 1
print(m, dict(st))
