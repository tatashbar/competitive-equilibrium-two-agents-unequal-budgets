"""Packing lemma, exact check. Integer weights w_g < t. D = {Z: w(Z) < t}. Q = max sum q s.t. q(Z) <= 1 on D.
Claim: some optimal q also has q(X) >= 1 for every X not in D. Certificate: rational q meeting all rows exactly, plus a
rational fractional cover y of the goods by D-sets with sum y = sum q (so q is optimal)."""
import numpy as np, sys, itertools, collections
from fractions import Fraction as F
from scipy.optimize import linprog
n_lo, n_hi, N, seed = map(int, sys.argv[1:5]); rng = np.random.default_rng(seed); c = collections.Counter(); bad = []
def rat(x): return F(x).limit_denominator(2000)
for it in range(N):
    n = int(rng.integers(n_lo, n_hi + 1)); w = [int(x) for x in rng.integers(1, 40, n)]; t = int(rng.integers(max(w) + 1, sum(w) + 1))
    subs = [Z for r in range(1, n + 1) for Z in itertools.combinations(range(n), r)]
    small = [Z for Z in subs if sum(w[j] for j in Z) < t]; big = [Z for Z in subs if sum(w[j] for j in Z) >= t]
    ind = lambda Z: [1.0 if j in Z else 0.0 for j in range(n)]
    A = [ind(Z) for Z in small]
    r1 = linprog(-np.ones(n), A_ub=A, b_ub=np.ones(len(A)), bounds=[(0, None)] * n, method='highs'); Q = -r1.fun
    r2 = linprog(-np.ones(n), A_ub=A + [[-x for x in ind(X)] for X in big], b_ub=[1] * len(A) + [-1] * len(big),
                 bounds=[(0, None)] * n, method='highs')
    d = linprog(np.ones(len(small)), A_ub=-np.array(A).T, b_ub=-np.ones(n), bounds=[(0, None)] * len(small), method='highs')
    q = [rat(x) for x in r2.x]; y = [rat(x) for x in d.x]; c['cases'] += 1
    okq = all(x >= 0 for x in q) and all(sum(q[j] for j in Z) <= 1 for Z in small) and all(sum(q[j] for j in X) >= 1 for X in big)
    oky = all(x >= 0 for x in y) and all(sum(y[i] for i, Z in enumerate(small) if g in Z) >= 1 for g in range(n))
    ok = okq and oky and sum(q) == sum(y)
    c['exact ok'] += ok
    if not ok and len(bad) < 3: bad.append((w, t, round(Q, 6), round(-r2.fun, 6) if r2.status == 0 else None, okq, oky))
print(dict(c)); [print(b) for b in bad]
