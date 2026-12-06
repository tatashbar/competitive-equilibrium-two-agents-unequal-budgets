"""Candidate 9-good market from boxfail (seed 58, case 1477, f=0.95). Integer values; full CE coverage by all Pareto splits."""
import numpy as np, itertools, sys, pickle
from po import setup, pareto, lp_interval
n = 8; rng = np.random.default_rng(58); B8 = np.array(list(itertools.product([0, 1], repeat=n)), dtype=float)
target = int(sys.argv[1]); f = float(sys.argv[2])
for it in range(target + 1):
    w1 = rng.random(n); w2 = rng.random(n); W1 = B8 @ w1; W2 = B8 @ w2
    po = [k for k in range(len(B8)) if not ((W1 > W1[k]) & (W2 < W2[k])).any()]
    k = rng.choice(po)
S = B8[k]; a1 = W1[k] - W1[W2 < W2[k]]; a2 = W2[W1 > W1[k]] - W2[k]
xi1, xi2 = f * a1.min(), f * a2.min()
v1 = np.round(np.r_[w1, xi1] * 1e6).astype(np.int64); v2 = np.round(np.r_[w2, xi2] * 1e6).astype(np.int64)
print('v1', v1.tolist()); print('v2', v2.tolist()); print('S', S.astype(int).tolist(), '+ x = good 8')
pickle.dump((v1, v2, S), open(f'cand9_{target}.pkl', 'wb'))
m, V1, V2, B, u1, u2 = setup(v1.astype(float), v2.astype(float))
P = pareto(u1, u2); ivs = []
for k in P:
    iv = lp_interval(B, u1, u2, k); ivs.append((k, iv))
    print(B[k].astype(int).tolist(), 'a=%.4f' % u1[k], 'interval', None if iv is None else tuple(round(x, 6) for x in iv))
iv = sorted([x for _, x in ivs if x is not None]); reach = 0.0; gaps = []
for lo, hi in iv:
    if lo > reach + 1e-9: gaps.append((reach, lo))
    reach = max(reach, hi)
print('gaps in coverage of r:', gaps, 'reach', reach)
