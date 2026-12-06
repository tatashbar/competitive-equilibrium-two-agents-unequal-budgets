"""gamma*-shared price for general neighbours: p = (g/a)(v1 - d), g = a/(1+a-a'), d supported on N = S' - S, 0<=d<=v1,
d(N) = a'-a, d(X & N) <= v1(X) - a for every X with v1(X) > a. (Agent-2 sides hold automatically, proof as one-good case.)
Feasible -> A and B both clear at gamma* with one price. Coverage by type."""
import numpy as np, sys, collections
from scipy.optimize import linprog
from po import setup, pareto
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); c = collections.Counter()
for it in range(N):
    v1 = rng.random(m) ** rng.choice([1, 2, 3, 4]); v2 = rng.random(m) ** rng.choice([1, 2, 3, 4])
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2)
    for i in range(len(P) - 1):
        k, k2 = P[i], P[i + 1]; S, Sp = B[k], B[k2]; a, ap = u1[k], u1[k2]
        if S.sum() == 0: continue
        Nn = Sp * (1 - S); L = S * (1 - Sp)
        typ = 'one-good swap' if (Sp.sum() == 1 and L.sum() == S.sum()) else ('gain only' if L.sum() == 0 else ('full swap' if (S * Sp).sum() == 0 else 'mixed'))
        X = B[u1 > a + 1e-12]
        A_ub = X * Nn; b_ub = X @ v1 - a
        r = linprog(np.zeros(m), A_ub=A_ub, b_ub=b_ub + 1e-13, A_eq=[Nn], b_eq=[ap - a], bounds=[(0, v1[j] if Nn[j] else 0) for j in range(m)], method='highs')
        c[typ] += 1; c[typ + ' ok'] += r.status == 0
print('m', m, dict(sorted(c.items())))
