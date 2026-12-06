"""Adversarial test of the weaker claim: neighbouring Pareto splits S and S+x (built with the box generator that breaks
the shared-price claim) have overlapping budget intervals. Counts shared-price failures too."""
import numpy as np, itertools, sys, collections
from scipy.optimize import linprog
from po import setup, pareto, lp_interval
n, N, seed, f = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]); rng = np.random.default_rng(seed)
B8 = np.array(list(itertools.product([0, 1], repeat=n)), dtype=float); st = collections.Counter()
def lp(rows, m):
    return linprog(np.zeros(m), A_ub=rows, b_ub=np.zeros(len(rows)), A_eq=np.ones((1, m)), b_eq=[1], bounds=[(0, None)] * m, method='highs').status == 0
for it in range(N):
    w1 = rng.random(n); w2 = rng.random(n); W1 = B8 @ w1; W2 = B8 @ w2
    po = [k for k in range(len(B8)) if not ((W1 > W1[k]) & (W2 < W2[k])).any()]
    k = rng.choice(po); a1 = W1[k] - W1[W2 < W2[k]]; a2 = W2[W1 > W1[k]] - W2[k]
    if not len(a1) or not len(a2): continue
    ff = f if f > 0 else rng.uniform(0.9, 0.999)
    v1 = np.r_[w1, ff * a1.min()]; v2 = np.r_[w2, ff * a2.min()]
    m, _, _, B, u1, u2 = setup(v1, v2); P = pareto(u1, u2)
    iS = int(np.where((B == np.r_[B8[k], 0]).all(1))[0][0]); iSp = int(np.where((B == np.r_[B8[k], 1]).all(1))[0][0])
    if iS not in P or iSp not in P or P.index(iSp) != P.index(iS) + 1: st['not consecutive'] += 1; continue
    st['pairs'] += 1
    IA = lp_interval(B, u1, u2, iS); IB = lp_interval(B, u1, u2, iSp)
    if IA is None or IB is None: st['empty interval'] += 1; continue
    if max(IA[0], IB[0]) > min(IA[1], IB[1]) + 1e-9: st['NO OVERLAP'] += 1; print('no overlap', it, IA, IB)
    # shared price check
    nb = len(B); comp = lambda j: nb - 1 - j
    Sx, Spx = B[iS], B[iSp]; F = u1 > u1[iS] + 1e-12; G = u2 > u2[comp(iSp)] + 1e-12
    rows = np.vstack([-(B[F] - Spx), -(B[G] - (1 - Sx)), -(Spx - Sx)[None]])
    if not lp(rows, m): st['shared-price fails'] += 1
print(n + 1, 'goods', f, dict(st))
