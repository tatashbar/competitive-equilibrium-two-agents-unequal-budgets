import numpy as np, itertools
from scipy.optimize import linprog
for w, t in [([12, 3, 27, 9, 38, 22, 38, 31], 136), ([10, 35, 7, 30, 35, 31, 8, 9], 64), ([10, 29, 12, 28, 23, 23, 24, 6], 125)]:
    n = len(w); subs = [Z for r in range(1, n + 1) for Z in itertools.combinations(range(n), r)]
    ind = lambda Z: [1.0 if j in Z else 0.0 for j in range(n)]
    small = [ind(Z) for Z in subs if sum(w[j] for j in Z) < t]
    Q = -linprog(-np.ones(n), A_ub=small, b_ub=np.ones(len(small)), bounds=[(0, None)] * n, method='highs').fun
    badX = []
    for X in subs:
        if sum(w[j] for j in X) < t: continue
        r = linprog(-np.ones(n), A_ub=small + [[-x for x in ind(X)]], b_ub=[1] * len(small) + [-1], bounds=[(0, None)] * n, method='highs')
        if -r.fun < Q - 1e-7: badX.append((X, sum(w[j] for j in X), round(-r.fun, 4)))
    print(w, t, 'Q', round(Q, 4), 'minimal bad sets:', [b for b in badX if not any(set(b2[0]) < set(b[0]) for b2 in badX)][:8])
