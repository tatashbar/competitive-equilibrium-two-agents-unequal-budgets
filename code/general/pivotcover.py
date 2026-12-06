"""Conjecture P: every r > 1 is covered by a split S in which agent 1 holds a pivot good (v1(g) > v1(T)), and every r < 1
by a split in which agent 2 holds a pivot good (v2(h) > v2(S)). If true, existence follows by peeling one good at a time."""
import numpy as np, sys
from po import *
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); LIM = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0; rng = np.random.default_rng(seed); bad = 0; tot = 0
for n in range(N):
    sd = rng.choice([0.6, 1.2, 2.0])
    _, v1, v2, B, u1, u2 = setup(np.exp(rng.normal(0, sd, m)), np.exp(rng.normal(0, sd, m)))
    po = pareto(u1, u2); nb = len(B); up = []; dn = []
    for k in po:
        S = B[k].astype(bool); a = u1[k]; c = u2[nb-1-k]
        piv1 = S.any() and v1[S].max() > 1 - a + 1e-12          # agent 1 holds g with v1(g) > v1(T)
        piv2 = (~S).any() and v2[~S].max() > 1 - c + 1e-12      # agent 2 holds h with v2(h) > v2(S)
        if not (piv1 or piv2): continue
        I = lp_interval(B, u1, u2, k)
        if I is None: continue
        if piv1: up.append(I)
        if piv2: dn.append(I)
    g1 = [x for x in gaps(up + [(0, LIM)]) if x[1] - x[0] > 1e-9]
    g2 = [x for x in gaps(dn + [(1/LIM, 1e7)]) if x[1] - x[0] > 1e-9]
    tot += 1
    if g1 or g2:
        bad += 1
        if bad <= 3: print('gap', g1, g2, np.round(v1, 3), np.round(v2, 3))
print(f'm={m}: markets {tot}, failing conjecture P {bad}')
