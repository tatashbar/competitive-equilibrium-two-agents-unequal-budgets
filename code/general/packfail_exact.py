"""Exact: for w=[12,3,27,9,38,22,38,31], t=136, X={1,2,4,6,7} (w(X)=137): packing optimum Q=7/5, but adding q(X)>=1 caps it at 11/8.
Certificates: a rational packing with sum 7/5; a rational dual (y on small sets, z on X) with value 11/8."""
import numpy as np, itertools
from fractions import Fraction as F
from scipy.optimize import linprog
w, t, X = [12, 3, 27, 9, 38, 22, 38, 31], 136, (1, 2, 4, 6, 7); n = 8
subs = [Z for r in range(1, n + 1) for Z in itertools.combinations(range(n), r)]; small = [Z for Z in subs if sum(w[j] for j in Z) < t]
ind = lambda Z: [1.0 if j in Z else 0.0 for j in range(n)]; A = [ind(Z) for Z in small]
q = [F(x).limit_denominator(100) for x in linprog(-np.ones(n), A_ub=A, b_ub=np.ones(len(A)), bounds=[(0, None)] * n, method='highs').x]
assert all(x >= 0 for x in q) and all(sum(q[j] for j in Z) <= 1 for Z in small); print('packing', q, 'sum', sum(q))
# dual of max 1.q s.t. A q <= 1, -1_X q <= -1: min sum y - z s.t. A^T y - z 1_X >= 1
Ad = np.array(A + [[-x for x in ind(X)]]).T
d = linprog(np.r_[np.ones(len(A)), -1], A_ub=-Ad, b_ub=-np.ones(n), bounds=[(0, None)] * (len(A) + 1), method='highs')
y = [F(x).limit_denominator(100) for x in d.x]
cov = [sum(y[i] for i, Z in enumerate(small) if g in Z) - (y[-1] if g in X else 0) for g in range(n)]
assert all(x >= 0 for x in y) and all(cv >= 1 for cv in cov); print('dual value', sum(y[:-1]) - y[-1], 'support', [(small[i], y[i]) for i in range(len(small)) if y[i]], 'z', y[-1])
