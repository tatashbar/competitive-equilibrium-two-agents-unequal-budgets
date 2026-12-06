"""Top case, R = T' minus S nonempty: tightest QB - Rmin, with the optimal r and q and the sets that bind."""
import numpy as np, sys, collections, itertools
from scipy.optimize import linprog
from po import setup, pareto
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); rows = []
for it in range(N):
    v1 = rng.random(m) ** rng.choice([1, 2, 3, 4]); v2 = rng.random(m) ** rng.choice([1, 2, 3, 4])
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2)
    for i in range(len(P) - 1):
        k, k2 = P[i], P[i + 1]; S, Sp = B[k], B[k2]
        if not (Sp.sum() == 1 and (S * Sp).sum() == 0): continue
        a, s, ap, sp = u1[k], u2[k], u1[k2], u2[k2]; e = int(np.argmax(Sp))
        if any(v2[j] >= sp for j in range(m) if j != e) or S.sum() == m - 1: continue
        Tp = [j for j in range(m) if j != e]; n = len(Tp)
        subs = [list(Z) for r in range(1, n + 1) for Z in itertools.combinations(Tp, r)]
        ind = lambda Z: [1.0 if j in Z else 0.0 for j in Tp]; Sv = [S[j] for j in Tp]
        W = [Z for Z in subs if v2[Z].sum() < s]; X = [Z for Z in subs if v1[Z].sum() > a]
        Zs = [Z for Z in subs if v2[Z].sum() < sp]; Ys = [Z for Z in subs if v1[Z].sum() > ap]
        ra = linprog(np.ones(n), A_ub=[ind(z) for z in W] + [[-x for x in ind(z)] for z in X], b_ub=[1] * len(W) + [-1] * len(X),
                     A_eq=[Sv], b_eq=[1], bounds=[(0, None)] * n, method='highs')
        rb = linprog(-np.ones(n), A_ub=[ind(z) for z in Zs] + [[-x for x in ind(z)] for z in Ys], b_ub=[1] * len(Zs) + [-1] * len(Ys), bounds=[(0, None)] * n, method='highs')
        rows.append((rb.fun * -1 - ra.fun, dict(v1=v1.round(3).tolist(), v2=v2.round(3).tolist(), e=e, S=[j for j in Tp if S[j]],
                     a=round(a, 3), s=round(s, 3), ap=round(ap, 3), sp=round(sp, 3), r=dict(zip(Tp, ra.x.round(3))), q=dict(zip(Tp, rb.x.round(3))),
                     Rmin=round(ra.fun, 4), QB=round(-rb.fun, 4))))
rows.sort(key=lambda x: x[0]); print(len(rows))
for d, r in rows[:4]: print(round(d, 4), r)
