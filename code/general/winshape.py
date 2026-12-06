"""Shape of windows: how B differs from A (items moved to agent 1: X, items moved to agent 2: Y), and which of A, B covers."""
import numpy as np, sys, collections
from po import *
from window import windows
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); cnt = collections.Counter()
for n in range(N):
    sd = rng.choice([0.6, 1.2, 2.0])
    _, v1, v2, B, u1, u2 = setup(np.exp(rng.normal(0, sd, m)), np.exp(rng.normal(0, sd, m)))
    po = pareto(u1, u2); nb = len(B)
    for lo, hi, ka, kb in windows(u1, u2, po):
        S, S2 = B[ka].astype(bool), B[kb].astype(bool)
        X = (~S & S2).sum(); Y = (S & ~S2).sum()
        IA = lp_interval(B, u1, u2, ka); IB = lp_interval(B, u1, u2, kb)
        ca = IA is not None and IA[0] <= lo + 1e-9 and IA[1] >= hi - 1e-9
        cb = IB is not None and IB[0] <= lo + 1e-9 and IB[1] >= hi - 1e-9
        cnt[(int(X), int(Y), 'A' if ca and not cb else 'B' if cb and not ca else 'both' if ca else 'split')] += 1
for k, v in sorted(cnt.items()): print(k, v)
