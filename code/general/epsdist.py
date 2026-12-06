import numpy as np, sys
sys.argv = ['g', 'full', '6', '0', '0']
src = open('ghunt.py').read().split('def score')[0]; exec(src)
from po import setup, pareto
rng = np.random.default_rng(3); m = 6
from collections import Counter
C = Counter(); ex = None
for it in range(150):
    v1 = rng.random(m); v2 = rng.random(m); _, v1, v2, B, u1, u2 = setup(v1, v2); P = pareto(u1, u2)
    for kA, kB in zip(P, P[1:]):
        S, Sp = B[kA], B[kB]
        if S.sum() == 0 or Sp.sum() == m or (S * (1 - Sp)).sum() > 0: continue
        if u1[kA] < .5 < u2[kB]: continue
        x = int(np.nonzero(Sp - S)[0][0]); Sj = [j for j in range(m) if S[j]]; Tj = [j for j in range(m) if not Sp[j]]
        ef = eps_star(B, u1, u2, kA, kB, []); e1 = eps_star(B, u1, u2, kA, kB, Sj); e2 = eps_star(B, u1, u2, kA, kB, Tj)
        e3 = eps_star(B, u1, u2, kA, kB, list(range(m)))
        C[(ef > 1e-9, e1 > 1e-9, e2 > 1e-9, e3 > 1e-9)] += 1
        if ef > 1e-9 and e1 <= 1e-9 and ex is None: ex = (Sj, x, v1.round(4).tolist(), v2.round(4).tolist(), ef, e1)
print(C); print(ex)
