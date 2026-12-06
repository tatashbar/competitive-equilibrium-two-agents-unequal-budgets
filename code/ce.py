"""Fisher market, 2 agents, additive strict valuations over m indivisible goods, budgets b1 = r, b2 = 1.
CE: allocation (S to agent 1, complement to agent 2) and prices p >= 0 with p(S) <= r, p(M\\S) <= 1, and every bundle an agent strictly prefers to its own costs more than its budget.
For each S the set of r admitting supporting prices is an interval; CE exists for generic r iff the union of these intervals covers (0, inf) up to finitely many points."""
import numpy as np, itertools
from scipy.optimize import linprog

def bundles(m):
    B = np.array(list(itertools.product([0, 1], repeat=m)), dtype=float)
    return B

def interval(v1, v2, S, B):
    """Return (lo, hi) for r such that S (0/1 vector for agent 1) is a CE allocation, or None."""
    m = len(v1); Sc = 1 - S
    u1 = B @ v1; u2 = B @ v2
    better1 = B[u1 > S @ v1 + 1e-12]; better2 = B[u2 > Sc @ v2 + 1e-12]
    # variables: p (m), r, eps. maximize eps.
    nv = m + 2; R = m; E = m + 1
    Aub = []; bub = []
    r_ = np.zeros(nv); r_[:m] = S; r_[R] = -1; Aub.append(r_); bub.append(0)          # p(S) - r <= 0
    r_ = np.zeros(nv); r_[:m] = Sc; Aub.append(r_); bub.append(1)                     # p(Sc) <= 1
    for T in better1:
        r_ = np.zeros(nv); r_[:m] = -T; r_[R] = 1; r_[E] = 1; Aub.append(r_); bub.append(0)   # r + eps <= p(T)
    for T in better2:
        r_ = np.zeros(nv); r_[:m] = -T; r_[E] = 1; Aub.append(r_); bub.append(-1)            # 1 + eps <= p(T)
    Aub = np.array(Aub); bub = np.array(bub)
    bounds = [(0, None)]*m + [(1e-9, 1e6), (None, 1)]
    c = np.zeros(nv); c[E] = -1
    res = linprog(c, A_ub=Aub, b_ub=bub, bounds=bounds, method='highs')
    if res.status != 0 or res.x[E] <= 1e-9: return None
    # closure: eps = 0, min and max r
    Aw = Aub.copy(); Aw[:, E] = 0
    out = []
    for sgn in (1, -1):
        c = np.zeros(nv); c[R] = sgn
        res = linprog(c, A_ub=Aw, b_ub=bub, bounds=bounds[:-1] + [(0, 0)], method='highs')
        out.append(res.x[R] if res.status == 0 else (0 if sgn == 1 else np.inf))
    return out[0], out[1]

def coverage(v1, v2, rmax=None):
    m = len(v1); B = bundles(m)
    ivs = []
    for S in B:
        iv = interval(v1, v2, S, B)
        if iv: ivs.append((iv[0], iv[1], tuple(S.astype(int))))
    ivs.sort()
    gaps = []; cur = 1e-9
    for lo, hi, S in ivs:
        if lo > cur + 1e-7: gaps.append((cur, lo))
        cur = max(cur, hi)
    if cur < 1e5: gaps.append((cur, np.inf))
    return gaps, ivs
