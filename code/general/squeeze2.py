"""Non-swap version. Adversarial search for a gap: minimize over markets the smallest overlap hi_A - lo_B (share units) between
neighbouring Pareto splits. A negative value would be a budget range with no equilibrium (verify exactly before believing)."""
import numpy as np, sys, time
from po import setup, pareto, lp_interval
m, secs, seed = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
sh = lambda r: r / (1 + r)
def score(v1, v2):
    _, _, _, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): return 9, None
    P = pareto(u1, u2); iv = [lp_interval(B, u1, u2, k) for k in P]
    if any(x is None for x in iv): return -1, ('empty', P)
    best = 9; arg = None
    nb = len(B)
    for i in range(len(P) - 1):
        if P[i + 1] == nb - 1 - P[i]: continue          # skip bundle swaps (proved to touch at 1/2)
        gap = sh(iv[i][1]) - sh(iv[i + 1][0])
        # ignore exact touching at a point (allowed: finitely many budgets); penalize only real gaps
        if gap < best: best, arg = gap, (sh(iv[i][1]), sh(iv[i + 1][0]))
    return best, arg
t0 = time.time(); bestall = 9; restarts = 0
while time.time() - t0 < secs:
    restarts += 1
    v1 = rng.random(m) ** 2; v2 = rng.random(m) ** 2; cur, arg = score(v1, v2); T = 0.05
    for step in range(300):
        s = rng.choice([0.3, 0.1, 0.02])
        w1 = np.abs(v1 * np.exp(s * rng.standard_normal(m))); w2 = np.abs(v2 * np.exp(s * rng.standard_normal(m)))
        sc, ag = score(w1, w2)
        if sc < cur or rng.random() < np.exp(-(sc - cur) / T): v1, v2, cur, arg = w1, w2, sc, ag
        T *= 0.98
        if cur < -1e-7:
            print('GAP candidate', cur, arg, 'v1', (v1 / v1.sum()).tolist(), 'v2', (v2 / v2.sum()).tolist(), flush=True); break
    if cur < bestall: bestall = cur; print(f'restart {restarts}: min overlap {cur:.6f} at {arg}', flush=True)
    if cur < -1e-7: break
print('done', m, 'restarts', restarts, 'best', bestall)
