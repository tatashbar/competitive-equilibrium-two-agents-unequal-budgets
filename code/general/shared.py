"""Favourite-good case (any case, not only II): is the shared set nonempty?  r >= 0 on T' with r(S) = 1,
r(Z) <= 1 for every Z in T' with v2(Z) < s', r(X) >= 1 for every X in T' with v1(X) > a."""
import numpy as np, sys, itertools, collections
from scipy.optimize import linprog
from po import setup, pareto
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); c = collections.Counter(); ex = []
for it in range(N):
    v1 = rng.random(m) ** rng.choice([1, 2, 3, 4]); v2 = rng.random(m) ** rng.choice([1, 2, 3, 4])
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2)
    for i in range(len(P) - 1):
        k, k2 = P[i], P[i + 1]; S, Sp = B[k], B[k2]
        if not (Sp.sum() == 1 and (S * Sp).sum() == 0) or S.sum() == 0: continue
        a, s, ap, sp = u1[k], u2[k], u1[k2], u2[k2]; e = int(np.argmax(Sp))
        if any(v2[j] >= sp for j in range(m) if j != e): continue
        Tp = [j for j in range(m) if j != e]; n = len(Tp)
        subs = [list(Z) for r in range(1, n + 1) for Z in itertools.combinations(Tp, r)]
        ind = lambda Z: np.array([1.0 if j in Z else 0.0 for j in Tp]); Sv = np.array([S[j] for j in Tp])
        Zs = [Z for Z in subs if v2[Z].sum() < sp]; X = [Z for Z in subs if v1[Z].sum() > a]
        res = linprog(np.zeros(n), A_ub=[ind(z) for z in Zs] + [-ind(z) for z in X], b_ub=[1] * len(Zs) + [-1] * len(X), A_eq=[Sv], b_eq=[1], bounds=[(0, None)] * n, method='highs')
        c['fav pairs'] += 1; c['shared nonempty'] += res.status == 0
        if res.status != 0 and len(ex) < 3: ex.append((v1.round(4).tolist(), v2.round(4).tolist(), e, [int(j) for j in Tp if S[j]]))
print('m', m, dict(c)); [print(x) for x in ex]
