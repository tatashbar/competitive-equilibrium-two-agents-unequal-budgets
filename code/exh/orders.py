"""Enumerate all additive (linearly representable) strict orders on subsets of m goods with x1>...>xm>0,
as regions of the arrangement sum_A x = sum_B x (A,B disjoint) in the sorted cone. BFS over sign vectors."""
import numpy as np, itertools, sys, pickle
from scipy.optimize import linprog
m = int(sys.argv[1])
H = []
for a in itertools.product([0, 1, -1], repeat=m):
    a = np.array(a)
    if (a == 0).all(): continue
    first = a[a != 0][0]
    if first < 0: continue                       # one sign per hyperplane
    if (a > 0).any() and (a < 0).any(): H.append(a)
H = np.array(H, float)
cone = np.array([np.eye(m)[i] - np.eye(m)[i+1] for i in range(m-1)] + [np.eye(m)[m-1]])
def feasible(sig):
    # find x with sig_h * (H x) >= 1, cone x >= 1 (scale-free strictness)
    A = -np.vstack([sig[:, None] * H, cone]); b = -np.ones(len(A))
    res = linprog(np.zeros(m), A_ub=A, b_ub=b, bounds=[(None, None)]*m, method='highs')
    return res.x if res.status == 0 else None
x0 = np.array([2.0**(m-1-i) for i in range(m)]) + np.random.default_rng(0).uniform(0, .01, m)
sig0 = np.sign(H @ x0)
seen = {tuple(sig0): x0}; queue = [sig0]
while queue:
    s = queue.pop()
    for h in range(len(H)):
        t = s.copy(); t[h] = -t[h]
        if tuple(t) in seen: continue
        x = feasible(t)
        if x is not None:
            seen[tuple(t)] = x; queue.append(t)
print(m, 'hyperplanes', len(H), 'regions', len(seen))
pickle.dump(list(seen.values()), open(f'orders{m}.pkl', 'wb'))
