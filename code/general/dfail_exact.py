"""Round 34: exact refutation of Conjecture D (value or counting points) in a 6-good market found by dhunt.py, plus the
exact full overlap with explicit rational prices."""
import itertools, sys
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog
v1f = [0.0646217822053208, 0.18428932528264302, 0.16186549547911952, 0.15141161322298352, 0.06461421992676994, 0.3731975638831633]
v2f = [0.07038036581380136, 0.21469825734332723, 0.1170963535174562, 0.160513641892094, 0.07561927297130701, 0.36169210846201416]
v1 = [round(t * 10**6) for t in v1f]; v2 = [round(t * 10**6) for t in v2f]; m = 6; print('v1', v1, 'v2', v2)
n1, n2 = sum(v1), sum(v2); M = frozenset(range(m))
subs = [frozenset(i for i in range(m) if k >> i & 1) for k in range(1 << m)]; V1 = {X: sum(v1[i] for i in X) for X in subs}; V2 = {X: sum(v2[i] for i in X) for X in subs}
assert len(set(V1.values())) == 64 and len(set(V2.values())) == 64
po = [S for S in subs if not any(V1[Y] >= V1[S] and V2[M - Y] >= V2[M - S] and (V1[Y] > V1[S] or V2[M - Y] > V2[M - S]) for Y in subs)]
po.sort(key=lambda S: V1[S]); S = frozenset({0, 2, 5}); Sp = frozenset({0, 2, 4, 5}); x = 4
assert po[po.index(S) + 1] == Sp; print('consecutive Pareto splits {0,2,5} -> {0,2,4,5}: OK')
a, s, ap, sp = F(V1[S], n1), F(V2[S], n2), F(V1[Sp], n1), F(V2[Sp], n2); w1, w2 = F(v1[x], n1), F(v2[x], n2)
Ap = [a, s, sp / (1 + sp - s), s / (1 - w2)]; Bp = [ap, sp, ap / (1 + ap - a), a / (1 - w1)]
def counting(S):
    T = M - S; pts = []
    for K in subs:
        if not K: continue
        k1, k2 = len(S & K), len(T & K)
        if all(len(X & K) >= k1 for X in subs if V1[X] > V1[S]) and all(len(W & K) >= k2 for W in subs if V2[W] > V2[T]): pts.append(F(k1, k1 + k2))
    return pts
hA = max(Ap + counting(S)); lB = min(Bp + counting(Sp))
print('max A point', hA, float(hA), ' min B point', lB, float(lB), ' D fails:', hA < lB)
def ce(own, r, strict=True):
    T = M - own; Fs = [U for U in subs if V1[U] > V1[own]]; Gs = [W for W in subs if V2[W] > V2[T]]
    ind = lambda U: [1 if i in U else 0 for i in range(m)]
    A_ = [ind(own) + [0], ind(T) + [0]] + [[-t for t in ind(U)] + [1] for U in Fs] + [[-t for t in ind(W)] + [1] for W in Gs]
    b_ = [float(r), 1] + [-float(r)] * len(Fs) + [-1] * len(Gs)
    res = linprog([0] * m + [-1], A_ub=A_, b_ub=b_, bounds=[(0, None)] * m + [(None, 1)], method='highs')
    for D in (10, 100, 1000, 10**4, 10**6):
        p = [F(float(t)).limit_denominator(D) for t in res.x[:m]]; cost = lambda U: sum(p[t] for t in U)
        if min(p) >= 0 and cost(own) <= r and cost(T) <= 1 and all(cost(U) > r for U in Fs) and all(cost(W) > 1 for W in Gs): return p
b = F(3, 5); r = b / (1 - b)
for nm, own in (('A', S), ('B', Sp)):
    p = ce(own, r); print(nm, 'strict CE at agent-1 share', b, 'prices', [str(t) for t in p] if p else None)
