"""Exact coverage sweep on certified rational endpoints, and the budget ratios at which a CE can fail.
Endpoints are rationals with denominators <= m, so floats of the same rational compare exactly."""
import numpy as np, pickle, sys, time
from fractions import Fraction as Fr
from collections import Counter
from scipy.optimize import linprog
m = int(sys.argv[1]); B, sup, lab = pickle.load(open(f'up{m}.pkl', 'rb')); nb = len(B)
(res,) = pickle.load(open(f'tables{m}.pkl', 'rb'))
def bits(mask): return [k for k in range(nb) if (mask >> k) & 1]
def q(x): return float(Fr(float(x)).limit_denominator(100)) if abs(x) < 1e5 else (np.inf if x > 0 else -np.inf)
def strict_at(S, b1, b2, r):
    Sv = B[S]; Sc = 1 - Sv; nv = m + 1; A = []; b = []
    def row(pv, e): x = np.zeros(nv); x[:m] = pv; x[m] = e; return x
    A.append(row(Sv, 0)); b.append(r); A.append(row(Sc, 0)); b.append(1)
    for T in b1: A.append(row(-B[T], 1)); b.append(-r)
    for T in b2: A.append(row(-B[T], 1)); b.append(-1)
    c = np.zeros(nv); c[m] = -1
    rs = linprog(c, A_ub=np.array(A), b_ub=np.array(b, float), bounds=[(0, None)]*m + [(None, 1)], method='highs')
    return rs.status == 0 and rs.x[m] > 1e-9
t0 = time.time(); tabs = []; sL = []; sH = []; I1 = np.zeros((nb, len(sup)), int); I2 = np.zeros((nb, len(lab)), int)
for k, u1s, u2s, tab in res:
    T = np.vectorize(q)(tab); T[~np.isfinite(tab[..., 0])] = [np.inf, -np.inf]; tabs.append(T)
    a = np.zeros(tab.shape[:2], bool); h = np.zeros(tab.shape[:2], bool)
    for i, U1 in enumerate(u1s):
        for j, U2 in enumerate(u2s):
            if np.isfinite(T[i, j, 0]):
                a[i, j] = strict_at(k, bits(U1), bits(U2), T[i, j, 0])
                if np.isfinite(T[i, j, 1]): h[i, j] = strict_at(k, bits(U1), bits(U2), T[i, j, 1])
    sL.append(a); sH.append(h)
    d1 = {u: i for i, u in enumerate(u1s)}; d2 = {u: i for i, u in enumerate(u2s)}
    I1[k] = [d1[u] for u in sup[:, k]]; I2[k] = [d2[u] for u in lab[:, nb-1-k]]
print('endpoint LPs done', round(time.time() - t0), flush=True)
E = sorted({x for T in tabs for x in T.reshape(-1) if np.isfinite(x) and x > 0})
gaps = 0; badpts = Counter(); badpairs = 0
for i in range(len(sup)):
    lo = np.array([tabs[k][I1[k, i], I2[k], 0] for k in range(nb)]); hi = np.array([tabs[k][I1[k, i], I2[k], 1] for k in range(nb)])
    aL = np.array([sL[k][I1[k, i], I2[k]] for k in range(nb)]); aH = np.array([sH[k][I1[k, i], I2[k]] for k in range(nb)])
    o = np.argsort(lo, axis=0); los = np.take_along_axis(lo, o, 0); his = np.take_along_axis(hi, o, 0)
    cm = np.maximum.accumulate(his, axis=0)
    g = ((los[1:] > cm[:-1]) & np.isfinite(los[1:])).any(0) | (los[0] > 0) | np.isfinite(cm[-1])
    gaps += int(g.sum())
    anybad = np.zeros(len(lab), bool)
    for x in E:   # CE at exactly r = x: some S with x strictly inside, or x an endpoint where strict prices exist
        ok = ((lo < x) & (x < hi)).any(0) | ((lo == x) & aL).any(0) | ((hi == x) & aH).any(0)
        nbad = int((~ok).sum()); anybad |= ~ok
        if nbad: badpts[Fr(x).limit_denominator(100)] += nbad
    badpairs += int(anybad.sum())
print(f'm={m}: pairs {len(sup)*len(lab)}, pairs with an open gap {gaps}, pairs with some isolated failure {badpairs}, {time.time()-t0:.0f}s')
print('ratios r = b1/b2 where CE fails for some preference pair (count of pairs):')
for x in sorted(badpts): print(f'  {x}: {badpts[x]}')
