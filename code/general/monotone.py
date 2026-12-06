"""Are the budget-range endpoints monotone along the Pareto chain (ordered by agent 1's value)?
If yes, CE at every generic budget is equivalent to neighbouring ranges overlapping."""
import numpy as np, sys, collections
from po import setup, pareto, lp_interval
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); st = collections.Counter()
for it in range(N):
    v1 = rng.random(m); v2 = rng.random(m)
    if rng.random() < 0.5: v1 = v1 ** 3; v2 = v2 ** 3
    _, _, _, B, u1, u2 = setup(v1, v2); P = pareto(u1, u2)
    iv = [lp_interval(B, u1, u2, k) for k in P]; st['markets'] += 1; st['splits'] += len(P)
    if any(x is None for x in iv): st['empty range'] += 1; continue
    lo = [x[0] for x in iv]; hi = [x[1] for x in iv]
    if any(lo[i + 1] < lo[i] - 1e-7 for i in range(len(lo) - 1)): st['lo not monotone'] += 1
    if any(hi[i + 1] < hi[i] - 1e-7 for i in range(len(hi) - 1)): st['hi not monotone'] += 1
    if any(lo[i + 1] > hi[i] + 1e-7 for i in range(len(lo) - 1)): st['NO OVERLAP'] += 1
    st['lo==prev hi (touch)'] += sum(abs(lo[i + 1] - hi[i]) < 1e-7 for i in range(len(lo) - 1))
print(m, dict(st))
