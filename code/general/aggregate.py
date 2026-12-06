"""Can the four value-weighted inequalities alone rule out a gap? Variables: certificate aggregates
A=(Atot,Btot,sig,tau), B=(A2,B2,sig2,tau2) >= 0, for fixed shares a<a', s<s', b. Feasible => aggregates are not enough."""
import numpy as np, itertools
from scipy.optimize import linprog
rng = np.random.default_rng(0); feas = []; tried = 0
for it in range(200000):
    a, a2 = sorted(rng.random(2)); s, s2 = sorted(rng.random(2)); b = rng.random()
    if not (a < b < s2): continue      # forced by the gap (shown in notes)
    tried += 1
    # x = [At, Bt, sg, tu, A2, B2, sg2, tu2]
    A_ub = [[a, 1 - a, -a, -(1 - a), 0, 0, 0, 0],                 # (1) strict -> <= -eps
            [s2, 1 - s, -s, -(1 - s), 0, 0, 0, 0],                # (2)
            [0, 0, 0, 0, a2, 1 - a, -a2, -(1 - a2)],              # (3)
            [0, 0, 0, 0, s2, 1 - s2, -s2, -(1 - s2)]]             # (4) strict
    b_ub = [-1e-6, 0, 0, -1e-6]
    A_eq = [[b, 1 - b, -b, -(1 - b), 0, 0, 0, 0], [0, 0, 0, 0, b, 1 - b, -b, -(1 - b)]]
    r = linprog(np.zeros(8), A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1, 1], bounds=[(0, None)] * 8, method='highs')
    if r.status == 0:
        feas.append((a, a2, s, s2, b, np.round(r.x, 3)))
        if len(feas) >= 3: break
print('tried', tried, 'feasible', len(feas)); [print(f) for f in feas]
