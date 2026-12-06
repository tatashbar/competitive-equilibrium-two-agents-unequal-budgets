"""Hypothesis U: for every pair there is one allocation that is a CE for ALL r > 1 (its interval is [L, inf) with L <= 1)."""
import numpy as np, pickle, sys
m = int(sys.argv[1]); B, sup, lab = pickle.load(open(f'up{m}.pkl', 'rb')); nb = len(B)
(res,) = pickle.load(open(f'tables{m}.pkl', 'rb'))
tabs = []; I1 = np.zeros((nb, len(sup)), int); I2 = np.zeros((nb, len(lab)), int)
for k, u1s, u2s, tab in res:
    tabs.append(tab); d1 = {u: i for i, u in enumerate(u1s)}; d2 = {u: i for i, u in enumerate(u2s)}
    I1[k] = [d1[u] for u in sup[:, k]]; I2[k] = [d2[u] for u in lab[:, nb-1-k]]
worst = 0; failU = 0; failD = 0; hist = {}
for i in range(len(sup)):
    lo = np.array([tabs[k][I1[k, i], I2[k], 0] for k in range(nb)]); hi = np.array([tabs[k][I1[k, i], I2[k], 1] for k in range(nb)])
    up = np.where(hi > 1e5, lo, np.inf).min(0)            # best start of an unbounded interval
    dn = np.where(lo < 1e-7, hi, -np.inf).max(0)          # best end of an interval starting at 0
    failU += int((up > 1 + 1e-7).sum()); failD += int((dn < 1 - 1e-7).sum())
    for v in np.round(up, 4): hist[v] = hist.get(v, 0) + 1
print(f'm={m}: pairs {len(sup)*len(lab)}; no single allocation for all r>1: {failU}; none for all r<1: {failD}')
print('distribution of best upward start L*:', dict(sorted(hist.items())))
