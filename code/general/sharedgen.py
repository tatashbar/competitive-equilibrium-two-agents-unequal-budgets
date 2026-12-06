"""General neighbours A=(S,T), B=(S',T'). Shared price: r >= 0 on M with r(S)=r(S')=1, r(Z)<=1 when v2(Z)<s', r(X)>=1 when
v1(X)>a. If feasible, A and B clear at the same budget 1/r(M) with the same price. Count by sub-case."""
import numpy as np, sys, collections
from scipy.optimize import linprog
from po import setup, pareto
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); c = collections.Counter()
for it in range(N):
    v1 = rng.random(m) ** rng.choice([1, 2, 3, 4]); v2 = rng.random(m) ** rng.choice([1, 2, 3, 4])
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2); D = B[u2 < 0]; 
    for i in range(len(P) - 1):
        k, k2 = P[i], P[i + 1]; S, Sp = B[k], B[k2]; a, s, ap, sp = u1[k], u2[k], u1[k2], u2[k2]
        if S.sum() == 0: continue
        Dm = B[(u2 < sp - 1e-12) & (B.sum(1) > 0)]; Um = B[u1 > a + 1e-12]
        res = linprog(np.zeros(m), A_ub=np.r_[Dm, -Um], b_ub=np.r_[np.ones(len(Dm)), -np.ones(len(Um))], A_eq=[S, Sp], b_eq=[1, 1], bounds=[(0, None)] * m, method='highs')
        single = Sp.sum() == 1 and (S * Sp).sum() == 0
        key = ('single' if single else 'other') + (' caseII' if sp <= .5 and a < .5 else '')
        c[key] += 1; c[key + ' shared ok'] += res.status == 0
print('m', m, dict(sorted(c.items())))
