"""Top case: S'={e}, e not in S, every other good has v2 < s'=v2(e). Compare lo_B with 1/(1+Qmax) (Qmax = max q(T')
with q(Z)<=1 on v2-small Z), and hi_A with beta*, s', and 1/(1+Qmax)."""
import numpy as np, sys, collections, itertools
from scipy.optimize import linprog
from po import setup, pareto, lp_interval
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
sh = lambda r: r / (1 + r); c = collections.Counter(); ex = []
for it in range(N):
    v1 = rng.random(m) ** rng.choice([1, 2, 3, 4]); v2 = rng.random(m) ** rng.choice([1, 2, 3, 4])
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2); iv = [lp_interval(B, u1, u2, k) for k in P]
    for i in range(len(P) - 1):
        k, k2 = P[i], P[i + 1]; S, Sp = B[k], B[k2]
        if not (Sp.sum() == 1 and (S * Sp).sum() == 0): continue
        a, s, ap, sp = u1[k], u2[k], u1[k2], u2[k2]
        e = int(np.argmax(Sp))
        if any(v2[j] >= sp for j in range(m) if j != e): continue
        Tp = [j for j in range(m) if j != e]
        Zs = [Z for r in range(1, len(Tp) + 1) for Z in itertools.combinations(Tp, r) if v2[list(Z)].sum() < sp]
        A = np.array([[1.0 if j in Z else 0 for j in Tp] for Z in Zs])
        Q = -linprog(-np.ones(len(Tp)), A_ub=A, b_ub=np.ones(len(Zs)), bounds=[(0, None)] * len(Tp), method='highs').fun
        hA = sh(iv[i][1]); lB = sh(iv[i + 1][0]); bq = 1 / (1 + Q); bs = sp / (1 + sp - s)
        c['top'] += 1; c['lB==1/(1+Q)'] += abs(lB - bq) < 1e-7; c['hiA>=1/(1+Q)'] += hA >= bq - 1e-9
        c['gap'] += hA < lB - 1e-9; c['caseII'] += sp <= .5
        if len(ex) < 6 and abs(lB - bq) > 1e-7: ex.append(('lBneq', round(lB, 4), round(bq, 4)))
print('m', m, dict(c)); [print(x) for x in ex]
