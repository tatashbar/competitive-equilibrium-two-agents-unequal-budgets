"""Targeted search for the 'triangle' gap pattern: three goods mostly valued by agent 2, each pair of them worth slightly more
to agent 1 than agent 1's bundle S at some Pareto split. Reports (i) neighbour gaps between non-swap Pareto splits and
(ii) true gaps in the union of all equilibrium ranges. Float screen only; verify exactly before believing."""
import numpy as np, sys, time
from po import setup, pareto, lp_interval
m, secs, seed = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
sh = lambda r: r / (1 + r)
best_nb = 9; best_true = 9; n = 0; t0 = time.time()
while time.time() - t0 < secs:
    n += 1
    v2 = rng.random(m) ** 3; v2[:3] = 1 + 0.3 * rng.random(3)
    v1 = rng.random(m) ** 2; v1[:3] = 0.25 + 0.1 * rng.random(3)
    _, _, _, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2); iv = [lp_interval(B, u1, u2, k) for k in P]
    if any(x is None for x in iv): print('EMPTY interval', v1.tolist(), v2.tolist(), flush=True); continue
    nb = len(B)
    for i in range(len(P) - 1):
        if P[i + 1] == nb - 1 - P[i]: continue
        g = sh(iv[i][1]) - sh(iv[i + 1][0])
        if g < best_nb:
            best_nb = g; print(f'{n}: neighbour overlap {g:.6f} at {sh(iv[i][1]):.4f},{sh(iv[i+1][0]):.4f}', flush=True)
            if g < -1e-7: print('NB GAP', (v1/v1.sum()).tolist(), (v2/v2.sum()).tolist(), flush=True)
    ivs = sorted((sh(lo), sh(hi)) for lo, hi in iv); cur = 0; tg = 0
    for lo, hi in ivs:
        if lo > cur + 1e-7: tg = max(tg, lo - cur)
        cur = max(cur, hi)
    if tg > 0: print('TRUE GAP', tg, (v1/v1.sum()).tolist(), (v2/v2.sum()).tolist(), flush=True)
print('done', m, n, 'best neighbour overlap', best_nb)
