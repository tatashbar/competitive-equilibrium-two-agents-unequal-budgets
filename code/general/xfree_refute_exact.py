"""Round 33: EXACT refutation of the free-good conjecture (Conjecture E) in a 6-good market, and exact check that the
original overlap still holds there.
Market: v1 = [100618, 69487, 203131, 149114, 191777, 285873], v2 = [166201, 144330, 96748, 143700, 233887, 215135].
(1) A = (S, T) with S = {2,5} and B = (S+x, T-x), x = 3, are consecutive Pareto splits (integer arithmetic).
(2) With x priced 0: A is a weak CE only for agent-2/agent-1 budget ratio R >= 4/3 (share <= 3/7); B only for R <= 1
    (share >= 1/2). Proved by rational dual certificates (weak LP duality). So no common budget with x free.
(3) Without that restriction, A and B are both strict CE at agent-1 share 9/20 (explicit rational prices)."""
import itertools
from fractions import Fraction as F
import numpy as np
from scipy.optimize import linprog
v1 = [100618, 69487, 203131, 149114, 191777, 285873]; v2 = [166201, 144330, 96748, 143700, 233887, 215135]; m = 6; x = 3
subs = [tuple((mask >> i) & 1 for i in range(m)) for mask in range(1 << m)]; val = lambda v, U: sum(a * b for a, b in zip(v, U))
comp = lambda U: tuple(1 - t for t in U)
# (1) Pareto splits and consecutiveness
po = [S for S in subs if not any(val(v1, Y) >= val(v1, S) and val(v2, comp(Y)) >= val(v2, comp(S)) and (val(v1, Y) > val(v1, S) or val(v2, comp(Y)) > val(v2, comp(S))) for Y in subs)]
po.sort(key=lambda S: val(v1, S)); S = (0, 0, 1, 0, 0, 1); Sp = (0, 0, 1, 1, 0, 1)
i = po.index(S); assert po[i + 1] == Sp; print('(1) consecutive Pareto splits: S={2,5}, S\'={2,3,5}: OK; distinct bundle values:', len({val(v1, U) for U in subs}) == 64 and len({val(v2, U) for U in subs}) == 64)
def lp_rows(own, sign_obj):
    """variables: p_j for j != x, then R. rows A z <= b. Objective: sign_obj * R (minimize)."""
    T = comp(own); idx = [j for j in range(m) if j != x]
    rows, rhs = [], []
    rows.append([own[j] for j in idx] + [0]); rhs.append(1)                       # p(own) <= 1
    rows.append([T[j] for j in idx] + [-1]); rhs.append(0)                         # p(T) <= R
    for X in subs:
        if val(v1, X) > val(v1, own): rows.append([-X[j] for j in idx] + [0]); rhs.append(-1)   # p(X) >= 1
    for W in subs:
        if val(v2, W) > val(v2, T): rows.append([-W[j] for j in idx] + [1]); rhs.append(0)      # p(W) >= R
    c = [0] * len(idx) + [sign_obj]
    return np.array(rows, float), np.array(rhs, float), c, rows, rhs
def certified_bound(own, sign_obj):
    A, b, c, rows, rhs = lp_rows(own, sign_obj)
    res = linprog(c, A_ub=A, b_ub=b, bounds=[(0, None)] * A.shape[1], method='highs')
    u = res.ineqlin.marginals   # duals (<= 0)
    for D in (10, 100, 1000, 10**5):
        uq = [min(F(float(t)).limit_denominator(D), F(0)) for t in u]
        # dual feasibility: A^T u <= c componentwise
        ok = all(sum(uq[r] * rows[r][j] for r in range(len(rows))) <= c[j] for j in range(len(c)))
        if ok: return res.fun, sum(uq[r] * rhs[r] for r in range(len(rows)))
    return res.fun, None
fA, LA = certified_bound(S, 1)       # min R for A (x free): certified lower bound LA
fB, LB = certified_bound(Sp, -1)     # min -R for B (x free): certified lower bound LB, so max R <= -LB
print('(2) A, x free: min R (float)', round(fA, 6), ' certified R >=', LA, ' => agent-1 share <=', 1 / (1 + LA))
print('    B, x free: max R (float)', round(-fB, 6), ' certified R <=', -LB, ' => agent-1 share >=', 1 / (1 - LB))
assert LA is not None and LB is not None and LA > -LB; print('    gap certified:', LA, '>', -LB)
# (3) strict CE for both at share 9/20 (r = agent1/agent2 = 9/11), unrestricted prices
r = F(9, 11)
def strict_ce(own):
    T = comp(own); Fs = [U for U in subs if val(v1, U) > val(v1, own)]; Gs = [W for W in subs if val(v2, W) > val(v2, T)]
    A_ = [list(own) + [0], list(T) + [0]] + [[-t for t in U] + [1] for U in Fs] + [[-t for t in W] + [1] for W in Gs]
    b_ = [float(r), 1] + [-float(r)] * len(Fs) + [-1] * len(Gs)
    res = linprog([0] * m + [-1], A_ub=A_, b_ub=b_, bounds=[(0, None)] * m + [(None, 1)], method='highs')
    for D in (10, 100, 1000, 10**4, 10**6):
        p = [F(float(t)).limit_denominator(D) for t in res.x[:m]]; cost = lambda U: sum(p[t] for t in range(m) if U[t])
        if min(p) >= 0 and cost(own) <= r and cost(T) <= 1 and all(cost(U) > r for U in Fs) and all(cost(W) > 1 for W in Gs): return p
for nm, own in (('A', S), ('B', Sp)):
    p = strict_ce(own); print('(3)', nm, 'strict CE at share 9/20, prices', [str(t) for t in p] if p else None, ' x price', p and str(p[x]))
