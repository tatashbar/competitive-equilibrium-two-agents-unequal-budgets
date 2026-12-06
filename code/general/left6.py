"""Round 31: collect one-good moves not settled by explicit points, S1, S1' or case I; dump structure and LP prices at hi_A and lo_B."""
import numpy as np, sys, pickle
from scipy.optimize import linprog
from po import setup, pareto, lp_interval
out = []
sh = lambda r: r / (1 + r)
def price_at(B, u1, u2, k, r):
    m = B.shape[1]; S = B[k]; Sc = 1 - S; nb = len(B); comp = nb - 1 - k
    F = B[u1 > u1[k] + 1e-12]; G = B[u2 > u2[comp] + 1e-12]
    A = [S, Sc] + [-T for T in F] + [-W for W in G]; b = [r, 1] + [-r] * len(F) + [-1] * len(G)
    res = linprog(np.zeros(m), A_ub=np.array(A), b_ub=np.array(b, float), bounds=[(0, None)] * m, method='highs-ds')
    return None if res.status else res.x
for m in (5, 6, 7, 8):
    for seed in range(6):
        rng = np.random.default_rng(1000 * m + seed)
        for it in range(250):
            v1 = rng.random(m) ** rng.choice([1, 2, 3, 4]); v2 = rng.random(m) ** rng.choice([1, 2, 3, 4])
            _, v1, v2, B, u1, u2 = setup(v1, v2)
            if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
            P = pareto(u1, u2)
            for i in range(len(P) - 1):
                k, k2 = P[i], P[i + 1]; S, Sp = B[k], B[k2]; a, s, ap, sp = u1[k], u2[k], u1[k2], u2[k2]
                if S.sum() == 0 or Sp.sum() == m or (S * (1 - Sp)).sum() > 0: continue
                w2 = sp - s; Ap = max(a, s, sp / (1 + sp - s), s / (1 - w2)); Bp = min(ap, sp, ap / (1 + ap - a), a / (1 + a - ap))
                if Ap >= Bp - 1e-12: continue
                Tp = 1 - Sp
                if ((v2 >= sp - 1e-12) * Tp).sum() > 0 or ((v1 >= 1 - a - 1e-12) * S).sum() > 0 or a < .5 < sp or s < .5 < ap: continue
                IA = lp_interval(B, u1, u2, k); IB = lp_interval(B, u1, u2, k2)
                out.append(dict(v1=v1, v2=v2, S=S, Sp=Sp, hiA=sh(IA[1]), loB=sh(IB[0]), pA=price_at(B, u1, u2, k, IA[1]), qB=price_at(B, u1, u2, k2, IB[0])))
print(len(out)); pickle.dump(out, open('left6.pkl', 'wb'))
for d in out[:10]:
    x = int(np.nonzero(d['Sp'] - d['S'])[0][0]); print('---- x =', x, 'S =', np.nonzero(d['S'])[0].tolist(), 'hiA', round(d['hiA'], 4), 'loB', round(d['loB'], 4))
    print(' v1', np.round(d['v1'], 3)); print(' v2', np.round(d['v2'], 3))
    print(' pA', None if d['pA'] is None else np.round(d['pA'] / max(d['pA'].max(), 1e-9), 3)); print(' qB', None if d['qB'] is None else np.round(d['qB'] / max(d['qB'].max(), 1e-9), 3))
