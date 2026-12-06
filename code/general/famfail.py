import numpy as np, sys, pickle
from famtest_lib import fam, meet
from po import setup, pareto, lp_interval
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
sh = lambda r: r / (1 + r); out = []
for it in range(N):
    v1 = rng.random(m) ** rng.choice([1, 2, 3]); v2 = rng.random(m) ** rng.choice([1, 2, 3])
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2)
    R = [fam(B, v1, v2, u1, u2, k, (0, 1, 2, 3)) for k in P]
    for i in range(len(P) - 1):
        if not meet([R[i]], [R[i + 1]]):
            f0, f1 = lp_interval(B, u1, u2, P[i]), lp_interval(B, u1, u2, P[i + 1])
            print('it', it, 'restricted', R[i], R[i + 1], 'true', sh(f0[0]), sh(f0[1]), sh(f1[0]), sh(f1[1]))
            print('  a,s', u1[P[i]], u2[P[i]], "a',s'", u1[P[i+1]], u2[P[i+1]], 'S', B[P[i]], "S'", B[P[i+1]])
            print('  v1', v1.tolist(), 'v2', v2.tolist())
            out.append((v1, v2, P[i], P[i + 1]))
pickle.dump(out, open(f'famfail_{m}.pkl', 'wb'))
