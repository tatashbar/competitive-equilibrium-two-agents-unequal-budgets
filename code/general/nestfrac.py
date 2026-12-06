"""Fractional nested packings for consecutive Pareto splits A=(S,T), B=(S',T').
rho  = max fractional packing (load <= 1 per good of T) of bundles U inside T that agent 1 prefers to S.
rho' = max fractional packing inside S' of bundles W that agent 2 prefers to T'.
A gap from these alone needs rho*rho' > 1. Report the max of rho*rho' over random markets (and over non-swap pairs)."""
import numpy as np, sys, itertools
from scipy.optimize import linprog
from po import setup, pareto
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
def pack(B, items, ok):
    idx = [i for i in range(len(B)) if ok[i] and not np.any(B[i][~items.astype(bool)])]
    if not idx: return 0.0
    # keep minimal sets only
    sets = [B[i] for i in idx]; sets = [s for s in sets if not any((t <= s).all() and (t != s).any() for t in sets)]
    G = np.array(sets).T[items.astype(bool)]
    r = linprog(-np.ones(len(sets)), A_ub=G, b_ub=np.ones(G.shape[0]), bounds=[(0, None)] * len(sets), method='highs')
    return -r.fun
best = (0, None); bestns = (0, None); cnt = 0
for it in range(N):
    v1 = rng.random(m) ** rng.choice([1, 2, 3]); v2 = rng.random(m) ** rng.choice([1, 2, 3])
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2); nb = len(B)
    for i in range(len(P) - 1):
        k, k2 = P[i], P[i + 1]; S, T = B[k], 1 - B[k]; Sp, Tp = B[k2], 1 - B[k2]
        rho = pack(B, T, u1 > u1[k] + 1e-12)
        rhop = pack(B, Sp, u2 > u2[nb - 1 - k2] + 1e-12)
        pr = rho * rhop; cnt += 1
        if pr > best[0]: best = (pr, (rho, rhop, it))
        if k2 != nb - 1 - k and pr > bestns[0]: bestns = (pr, (rho, rhop, it))
print('m', m, 'pairs', cnt, 'max rho*rho\'', best, 'non-swap', bestns)
