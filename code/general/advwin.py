"""Adversarial search aimed at the window step: minimize the overlap of A's and B's equilibrium intervals inside a window.
Score = min over windows of log(cover_hi) - log(cover_lo') style margin; negative would be a counterexample to hypothesis W."""
import numpy as np, sys, time
from po import *
from window import windows
def score(x, m):
    _, v1, v2, B, u1, u2 = setup(np.exp(x[:m]), np.exp(x[m:]))
    po = pareto(u1, u2); best = np.inf; nwin = 0
    for lo, hi, ka, kb in windows(u1, u2, po):
        nwin += 1
        IA = lp_interval(B, u1, u2, ka); IB = lp_interval(B, u1, u2, kb)
        ivs = [x for x in [IA, IB] if x]
        if gaps(ivs + [(0, lo), (hi, 1e7)]): return -1.0, nwin, (v1, v2, lo, hi, IA, IB)
        # margin: how much A's top end exceeds B's bottom end inside the window (log scale), or full cover margin
        ma = np.log(min(IA[1], 1e6) / hi) if IA and IA[0] <= lo + 1e-9 else -np.inf
        mb = np.log(lo / max(IB[0], 1e-9)) if IB and IB[1] >= hi - 1e-9 else -np.inf
        mab = np.log(IA[1] / IB[0]) if IA and IB and IA[0] <= lo + 1e-9 and IB[1] >= hi - 1e-9 else -np.inf
        best = min(best, max(ma, mb, mab))
    return best, nwin, None
m, T, seed = int(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
t0 = time.time(); runs = 0; worst = np.inf; tested = 0
while time.time() - t0 < T:
    x = rng.normal(0, rng.choice([0.6, 1.2, 2.0]), 2 * m); s, nw, ce = score(x, m); tested += 1
    if nw == 0: continue
    runs += 1; temp = 0.3
    for it in range(150):
        y = x + rng.normal(0, 0.15, 2 * m); s2, nw2, ce = score(y, m); tested += 1
        if ce is not None: print('COUNTEREXAMPLE', ce); sys.exit()
        if nw2 and (s2 < s or rng.random() < np.exp((s - s2) / temp)): x, s = y, s2
        temp *= 0.97
    worst = min(worst, s)
print(f'm={m}: annealing runs {runs}, markets tested {tested}, smallest margin {worst:.4g} (positive = A or B covers every window)')
