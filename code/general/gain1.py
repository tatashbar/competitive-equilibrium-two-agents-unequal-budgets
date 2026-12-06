"""Round 30: gain-only pairs S' = S + N. Count shared-price failures by |N|; for failures report a,s,a',s', A range, B range."""
import numpy as np, sys, collections
from scipy.optimize import linprog
from po import setup, pareto, lp_interval
m, Nit, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); c = collections.Counter(); shown = 0
for it in range(Nit):
    v1 = rng.random(m) ** rng.choice([1, 2, 3, 4]); v2 = rng.random(m) ** rng.choice([1, 2, 3, 4])
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2)
    for i in range(len(P) - 1):
        k, k2 = P[i], P[i + 1]; S, Sp = B[k], B[k2]; a, s, ap, sp = u1[k], u2[k], u1[k2], u2[k2]
        if S.sum() == 0 or Sp.sum() == m or (S * (1 - Sp)).sum() > 0: continue
        n = int((Sp - S).sum())
        Dm = B[(u2 < sp - 1e-12) & (B.sum(1) > 0)]; Um = B[u1 > a + 1e-12]
        res = linprog(np.zeros(m), A_ub=np.r_[Dm, -Um], b_ub=np.r_[np.ones(len(Dm)), -np.ones(len(Um))], A_eq=[S, Sp], b_eq=[1, 1], bounds=[(0, None)] * m, method='highs')
        c[('N', n)] += 1
        if res.status != 0:
            c[('fail', n)] += 1
            IA = lp_interval(B, u1, u2, k); IB = lp_interval(B, u1, u2, k2)
            sh = lambda r: r / (1 + r)
            if shown < 12:
                shown += 1
                print(f'|N|={n} a={a:.3f} s={s:.3f} a\'={ap:.3f} s\'={sp:.3f} A=[{sh(IA[1]):.3f},{sh(IA[0]):.3f}] B=[{sh(IB[1]):.3f},{sh(IB[0]):.3f}] gam*={a/(1+a-ap):.3f} beta*={sp/(1+sp-s):.3f} alpha*={ap/(1+ap-a):.3f}')
print('m', m, dict(sorted(c.items())))
