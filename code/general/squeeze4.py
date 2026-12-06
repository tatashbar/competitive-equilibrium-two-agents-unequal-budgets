"""Adversarial annealing on the four-number restricted ranges: minimise hi4_A - lo4_B over neighbouring Pareto splits.
A negative value means the four-number family alone cannot prove overlap there (true ranges may still overlap; checked)."""
import numpy as np, sys, time
from po import setup, pareto, lp_interval
from spanprice_lib import rng_span
m, secs, seed = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
sh = lambda r: r / (1 + r)
def score(v1, v2):
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): return 9, None
    P = pareto(u1, u2); R = [rng_span(B, v1, v2, u1, u2, k) for k in P]
    best = 9; arg = None
    for i in range(len(P) - 1):
        if R[i] is None or R[i + 1] is None: return -1, ('none', i)
        g = R[i][1] - R[i + 1][0]
        if g < best:
            best = g; arg = (round(R[i][1], 5), round(R[i + 1][0], 5))
            if g < -1e-7:
                f0, f1 = lp_interval(B, u1, u2, P[i]), lp_interval(B, u1, u2, P[i + 1])
                arg = arg + ('true', round(sh(f0[1]), 5), round(sh(f1[0]), 5))
    return best, arg
t0 = time.time(); bestall = 9
while time.time() - t0 < secs:
    v1 = rng.random(m) ** 2; v2 = rng.random(m) ** 2; cur, arg = score(v1, v2); T = 0.05
    for step in range(200):
        s = rng.choice([0.3, 0.1, 0.02])
        w1 = np.abs(v1 * np.exp(s * rng.standard_normal(m))); w2 = np.abs(v2 * np.exp(s * rng.standard_normal(m)))
        sc, ag = score(w1, w2)
        if sc < cur or rng.random() < np.exp(-(sc - cur) / T): v1, v2, cur, arg = w1, w2, sc, ag
        T *= 0.97
        if time.time() - t0 > secs: break
    if cur < bestall: bestall = cur; print(f'min restricted overlap {cur:.6f} at {arg}', flush=True)
    if cur < -1e-7: print('FAIL4', (v1 / v1.sum()).tolist(), (v2 / v2.sum()).tolist(), flush=True)
print('done', m, 'best', bestall)
