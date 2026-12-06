"""Lemma E with the box property imposed abstractly (no real moving good).
n goods, generic w1, w2; S Pareto (no U with w1(U) > w1(S) and w2(U) < w2(S)).
xi1 < min{w1(S) - w1(U) : w2(U) < w2(S)}, xi2 < min{w2(U) - w2(S) : w1(U) > w1(S)}  (box property).
Up = {w1 > w1(S) - xi1}, Down = {w2 < w2(S) + xi2}. Want p >= 0, sum 1, p(D) <= p(S) <= p(U)."""
import numpy as np, itertools, sys, collections
from scipy.optimize import linprog
n, N, seed, how = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; rng = np.random.default_rng(seed)
B = np.array(list(itertools.product([0, 1], repeat=n)), dtype=float)
st = collections.Counter(); ex = []
while st['cases'] < N:
    w1 = rng.random(n); w2 = rng.random(n); W1 = B @ w1; W2 = B @ w2
    po = [k for k in range(len(B)) if not ((W1 > W1[k]) & (W2 < W2[k])).any()]
    k = rng.choice(po); S = B[k]
    a1 = W1[k] - W1[W2 < W2[k]]; a2 = W2[W1 > W1[k]] - W2[k]
    m1 = a1.min() if len(a1) else W1[k] + 1; m2 = a2.min() if len(a2) else 1 + W2.max()
    f = (1 - 1e-9) if how == 'max' else rng.random()
    xi1, xi2 = f * m1, (f if how == 'max' else rng.random()) * m2
    Up = W1 > W1[k] - xi1; Dn = W2 < W2[k] + xi2
    rows = np.vstack([-(B[Up] - S), (B[Dn] - S)])
    r = linprog(np.zeros(n), A_ub=rows, b_ub=np.zeros(len(rows)), A_eq=np.ones((1, n)), b_eq=[1], bounds=[(0, None)] * n, method='highs')
    st['cases'] += 1
    if r.status: st['fail'] += 1; ex.append((np.round(w1, 3).tolist(), np.round(w2, 3).tolist(), S.astype(int).tolist(), round(xi1, 3), round(xi2, 3)))
print(n, how, dict(st)); [print(e) for e in ex[:3]]
