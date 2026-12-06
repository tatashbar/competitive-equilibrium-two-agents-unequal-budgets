"""Case II (s' <= 1/2): check the disjunction lo_B <= a or hi_A >= s', and print the hard pairs (both fail)."""
import numpy as np, sys, pickle
from po import setup, pareto, lp_interval
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
sh = lambda r: r / (1 + r); n2 = 0; hard = []
for it in range(N):
    v1 = rng.random(m) ** rng.choice([1, 2, 3]); v2 = rng.random(m) ** rng.choice([1, 2, 3])
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2); iv = [lp_interval(B, u1, u2, k) for k in P]
    for i in range(len(P) - 1):
        k, k2 = P[i], P[i + 1]; a = u1[k]; sp = u2[k2]
        if sp > 0.5: continue
        n2 += 1; hiA = sh(iv[i][1]); loB = sh(iv[i + 1][0])
        if hiA < sp - 1e-9 and loB > a + 1e-9:
            hard.append(dict(v1=v1, v2=v2, S=B[k], Sp=B[k2], a=a, s=u2[k], ap=u1[k2], sp=sp, hiA=hiA, loB=loB))
print('m', m, 'case II pairs', n2, 'hard', len(hard))
for h in hard[:6]: print({k: (np.round(v, 3) if hasattr(v, '__len__') else round(float(v), 4)) for k, v in h.items()})
pickle.dump(hard, open(f'case2_hard_{m}.pkl', 'wb'))
