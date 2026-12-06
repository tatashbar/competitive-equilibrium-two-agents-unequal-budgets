"""Exact Farkas certificate that the switching claim fails for the 9-good candidate.
Integer values. A = (S, T), B = (S', T') consecutive Pareto splits, S' = S + x.
Joint weak CE needs p >= 0 (not all 0) with: p(U) >= p(S') for v1(U) > v1(S); p(W) >= p(T) for v2(W) > v2(T'); p(S') >= p(S).
Certificate: y >= 0 with sum_j y_j * row_j >= 1 in every coordinate (rows written as 'expr <= 0')."""
import numpy as np, itertools, pickle, sys
from fractions import Fraction as Fr
from scipy.optimize import linprog
v1, v2, S8 = pickle.load(open(sys.argv[1], 'rb')); v1 = [int(x) for x in v1]; v2 = [int(x) for x in v2]; m = len(v1)
subs = list(itertools.product([0, 1], repeat=m))
val = lambda v, U: sum(a * b for a, b in zip(v, U))
tot1, tot2 = sum(v1), sum(v2)
S = tuple(int(x) for x in S8) + (0,); Sp = S[:-1] + (1,); T = tuple(1 - x for x in S); Tp = tuple(1 - x for x in Sp)
# exact Pareto check and consecutiveness
pts = {U: (val(v1, U), tot2 - val(v2, U)) for U in subs}
assert len(set(p[0] for p in pts.values())) == len(subs) and len(set(p[1] for p in pts.values())) == len(subs), 'not generic'
dom = lambda U, V: pts[V][0] >= pts[U][0] and pts[V][1] >= pts[U][1] and pts[V] != pts[U]
PO = sorted([U for U in subs if not any(dom(U, V) for V in subs)], key=lambda U: pts[U][0])
i = PO.index(S); assert PO[i + 1] == Sp, 'not consecutive'
print('S and S+x are consecutive Pareto splits:', S, Sp)
Fam = [U for U in subs if val(v1, U) > val(v1, S)]; Gam = [W for W in subs if val(v2, W) > val(v2, Tp)]
rows = [tuple(Sp[t] - U[t] for t in range(m)) for U in Fam] + [tuple(T[t] - W[t] for t in range(m)) for W in Gam] + [tuple(S[t] - Sp[t] for t in range(m))]
A = np.array(rows, float)
r = linprog(np.ones(len(rows)), A_ub=-A.T, b_ub=-np.ones(m), bounds=[(0, None)] * len(rows), method='highs')
assert r.status == 0, 'no certificate found'
for D in (10, 100, 1000, 10**6):
    y = [Fr(float(x)).limit_denominator(D) for x in r.x]
    if min(y) < 0: continue
    comb = [sum(y[j] * rows[j][t] for j in range(len(rows))) for t in range(m)]
    if all(c > 0 for c in comb):
        used = [(j, y[j]) for j in range(len(rows)) if y[j] > 0]
        print('EXACT certificate, denominators <=', D, '; rows used', len(used), '; combination', [str(c) for c in comb])
        lab = lambda j: ('F (agent 1 prefers to S)', Fam[j]) if j < len(Fam) else (('G (agent 2 prefers to T\')', Gam[j - len(Fam)]) if j < len(Fam) + len(Gam) else ('S\' vs S', None))
        for j, w in used: print('  ', str(w), *lab(j))
        break
else: print('rationalization failed')
