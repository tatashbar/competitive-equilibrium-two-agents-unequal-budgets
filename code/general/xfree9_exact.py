"""Exact: in the 9-good market (no single shared price), A=(S,T) and B=(S+x,T-x), x=8, are both weak CE at agent-1
share 2/5 (ratio r = 2/3) with x priced 0, using two different rational prices. Checks every bundle with Fractions."""
import itertools
from fractions import Fraction as F
from scipy.optimize import linprog
import numpy as np
v1 = [535600, 422862, 870019, 794428, 649217, 2171, 366685, 432237, 415893]; v2 = [832729, 632585, 775100, 373071, 41501, 816221, 923667, 632150, 600542]
m = 9; x = 8; r = F(2, 3); subs = list(itertools.product([0, 1], repeat=m)); val = lambda v, U: sum(a * b for a, b in zip(v, U))
def find(S):
    T = tuple(1 - t for t in S)
    Fs = [U for U in subs if val(v1, U) > val(v1, S)]; Gs = [W for W in subs if val(v2, W) > val(v2, T)]
    A = [list(S) + [0], list(T) + [0]] + [[-u for u in U] + [1] for U in Fs] + [[-w for w in W] + [1] for W in Gs]
    b = [float(r), 1] + [-float(r)] * len(Fs) + [-1] * len(Gs)
    res = linprog([0] * m + [-1], A_ub=A, b_ub=b, bounds=[(0, 0) if j == x else (0, None) for j in range(m)] + [(None, 1)], method='highs')
    assert res.status == 0, res.message
    for D in (10, 100, 1000, 10**4, 10**6):
        p = [F(float(t)).limit_denominator(D) for t in res.x[:m]]; p[x] = F(0)
        cost = lambda U: sum(p[t] for t in range(m) if U[t])
        if cost(S) <= r and cost(T) <= 1 and all(cost(U) >= r for U in Fs) and all(cost(W) >= 1 for W in Gs):
            strict = all(cost(U) > r for U in Fs) and all(cost(W) > 1 for W in Gs)
            return p, strict
    return None, None
S = (0, 0, 1, 1, 1, 0, 0, 0, 0); Sp = (0, 0, 1, 1, 1, 0, 0, 0, 1)
for nm, X in (('A', S), ('B', Sp)):
    p, strict = find(X); print(nm, 'share 2/5, x price 0:', [str(t) for t in p] if p else None, 'strict' if strict else 'weak')
