"""Top case. Key lemma test: max q(T') s.t. q(Z)<=1 (v2(Z)<s'), q(X)>=1 (v2(X)>=s'), q(S)=1 equals Qmax (no extra rows).
If so, one price p = b*(q on T', 1 on e), b = 1/(1+Q), supports both A and B."""
import numpy as np, sys, collections, itertools
from scipy.optimize import linprog
from po import setup, pareto
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
c = collections.Counter(); ex = []
for it in range(N):
    v1 = rng.random(m) ** rng.choice([1, 2, 3, 4]); v2 = rng.random(m) ** rng.choice([1, 2, 3, 4])
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2)
    for i in range(len(P) - 1):
        k, k2 = P[i], P[i + 1]; S, Sp = B[k], B[k2]
        if not (Sp.sum() == 1 and (S * Sp).sum() == 0): continue
        sp = u2[k2]; e = int(np.argmax(Sp))
        if any(v2[j] >= sp for j in range(m) if j != e): continue
        Tp = [j for j in range(m) if j != e]; n = len(Tp)
        subs = [Z for r in range(1, n + 1) for Z in itertools.combinations(Tp, r)]
        ind = lambda Z: [1.0 if j in Z else 0 for j in Tp]
        Zs = [ind(Z) for Z in subs if v2[list(Z)].sum() < sp]; Xs = [ind(Z) for Z in subs if v2[list(Z)].sum() >= sp]
        Q = -linprog(-np.ones(n), A_ub=Zs, b_ub=np.ones(len(Zs)), bounds=[(0, None)] * n, method='highs').fun
        Sv = [S[j] for j in Tp]
        r = linprog(-np.ones(n), A_ub=Zs + [[-x for x in X] for X in Xs], b_ub=[1] * len(Zs) + [-1] * len(Xs),
                    A_eq=[Sv], b_eq=[1], bounds=[(0, None)] * n, method='highs')
        c['top'] += 1; ok = r.status == 0 and abs(-r.fun - Q) < 1e-7; c['key lemma ok'] += ok
        r2 = linprog(-np.ones(n), A_ub=Zs + [[-x for x in X] for X in Xs], b_ub=[1] * len(Zs) + [-1] * len(Xs),
                     bounds=[(0, None)] * n, method='highs')
        c['without S row ok'] += r2.status == 0 and abs(-r2.fun - Q) < 1e-7
        if not ok and len(ex) < 4: ex.append((v1.round(4).tolist(), v2.round(4).tolist(), S.tolist(), e, Q, r.status))
print('m', m, dict(c)); [print(x) for x in ex]
