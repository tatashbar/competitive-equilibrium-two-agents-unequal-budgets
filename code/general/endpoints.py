"""For neighbouring Pareto splits A < B, compare hi_A and lo_B (as budget shares b = r/(1+r)) with the value window
W = (max(a, 1-c), min(a', 1-c')). Where inside the window do the endpoints fall?"""
import numpy as np, sys, collections
from po import setup, pareto, lp_interval
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); st = collections.Counter(); rows = []
sh = lambda r: r / (1 + r)
for it in range(N):
    v1 = rng.random(m) ** 2; v2 = rng.random(m) ** 2
    _, _, _, B, u1, u2 = setup(v1, v2); P = pareto(u1, u2); nb = len(B)
    iv = [lp_interval(B, u1, u2, k) for k in P]
    for i in range(len(P) - 1):
        kA, kB = P[i], P[i + 1]; a, a2 = u1[kA], u1[kB]; c, c2 = 1 - u2[kA], 1 - u2[kB]
        lo_w, hi_w = max(a, 1 - c), min(a2, 1 - c2)
        if lo_w >= hi_w: continue
        hA, lB = sh(iv[i][1]), sh(iv[i + 1][0]); st['windows'] += 1
        X = int(((B[kB] - B[kA]) > 0).sum()); Y = int(((B[kA] - B[kB]) > 0).sum())
        pos_h = (hA - lo_w) / (hi_w - lo_w); pos_l = (lB - lo_w) / (hi_w - lo_w)
        rows.append((X, Y, pos_l, pos_h))
        if hA >= hi_w - 1e-9: st['hi_A reaches window top'] += 1
        if lB <= lo_w + 1e-9: st['lo_B at window bottom'] += 1
        if hA < hi_w - 1e-9 and lB > lo_w + 1e-9: st['both interior'] += 1
R = np.array(rows); print(m, dict(st))
if len(R):
    print('pos of lo_B in window: min/median/max', np.round([R[:, 2].min(), np.median(R[:, 2]), R[:, 2].max()], 3))
    print('pos of hi_A in window: min/median/max', np.round([R[:, 3].min(), np.median(R[:, 3]), R[:, 3].max()], 3))
    print('min overlap (hi_A - lo_B) in window units', round((R[:, 3] - R[:, 2]).min(), 4))
