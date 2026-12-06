"""Reduced (1,0) statement after pricing the moving good at 0.
On n goods with generic additive w1, w2: Up = {U : w1(U) > al}, Down = {D : w2(D) < ga}, S in Up and Down.
Want p >= 0, sum 1, with p(D) <= p(S) <= p(U) for all D in Down, U in Up.
mode 'any': S random in Up&Down.  mode 'po': S Pareto (no U with w1(U) > w1(S), w2(U) < w2(S))."""
import numpy as np, itertools, sys, collections
from scipy.optimize import linprog
n, N, seed, mode = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; rng = np.random.default_rng(seed)
B = np.array(list(itertools.product([0, 1], repeat=n)), dtype=float)
st = collections.Counter()
while st['cases'] < N:
    w1 = rng.random(n); w2 = rng.random(n); W1 = B @ w1; W2 = B @ w2
    al = rng.random() * w1.sum(); ga = rng.random() * w2.sum()
    Up = W1 > al; Dn = W2 < ga; both = np.where(Up & Dn)[0]
    if len(both) == 0: continue
    if mode == 'po':
        po = [k for k in both if not ((W1 > W1[k]) & (W2 < W2[k])).any()]
        if not po: continue
        k = rng.choice(po)
    else: k = rng.choice(both)
    S = B[k]
    rows = np.vstack([-(B[Up] - S), (B[Dn] - S)])
    r = linprog(np.zeros(n), A_ub=rows, b_ub=np.zeros(len(rows)), A_eq=np.ones((1, n)), b_eq=[1], bounds=[(0, None)] * n, method='highs')
    st['cases'] += 1; st['ok' if r.status == 0 else 'fail'] += 1
    st['nboth=%d' % min(len(both), 5)] += 1
print(n, mode, dict(st))
