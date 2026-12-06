"""Exact check: in the 9-good candidate, A = (S, T) and B = (S+x, T-x) are each strict CE at the same budget r,
with different prices. Strict CE: own bundle costs <= budget; every strictly preferred bundle costs > budget."""
import numpy as np, itertools, pickle, sys
from fractions import Fraction as Fr
from scipy.optimize import linprog
v1, v2, S8 = pickle.load(open(sys.argv[1], 'rb')); r = Fr(sys.argv[2]); v1 = [int(x) for x in v1]; v2 = [int(x) for x in v2]; m = len(v1)
subs = list(itertools.product([0, 1], repeat=m)); val = lambda v, U: sum(a * b for a, b in zip(v, U))
def strict_ce(S):
    T = tuple(1 - x for x in S)
    F = [U for U in subs if val(v1, U) > val(v1, S)]; G = [W for W in subs if val(v2, W) > val(v2, T)]
    # variables p (m), eps; maximize eps: p(S) <= r, p(T) <= 1, p(U) >= r + eps, p(W) >= 1 + eps
    A = [list(S) + [0], list(T) + [0]] + [[-u for u in U] + [1] for U in F] + [[-w for w in W] + [1] for W in G]
    b = [float(r), 1] + [-float(r)] * len(F) + [-1] * len(G)
    res = linprog([0] * m + [-1], A_ub=A, b_ub=b, bounds=[(0, None)] * m + [(None, 1)], method='highs')
    if res.status or res.x[-1] <= 0: return None
    for D in (10, 100, 1000, 10**4, 10**6):
        p = [Fr(float(x)).limit_denominator(D) for x in res.x[:m]]
        cost = lambda U: sum(p[t] for t in range(m) if U[t])
        if min(p) >= 0 and cost(S) <= r and cost(T) <= 1 and all(cost(U) > r for U in F) and all(cost(W) > 1 for W in G): return p
    return 'rat-fail'
S = tuple(int(x) for x in S8) + (0,); Sp = S[:-1] + (1,)
for name, X in (('A = (S, T)', S), ('B = (S+x, T-x)', Sp)):
    p = strict_ce(X); print(name, 'r =', r, 'strict CE prices:', p if p is None or p == 'rat-fail' else [str(q) for q in p])
