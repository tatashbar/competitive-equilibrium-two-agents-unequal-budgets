"""Exact check that the cone-restricted four-number family fails for one neighbouring pair (4 goods), while the true
ranges overlap. Integer values; Farkas certificates found in floats, verified in Fractions."""
import numpy as np, itertools
from fractions import Fraction as F
from scipy.optimize import linprog
v1 = [665, 4746, 4293, 296]; v2 = [3286, 3374, 2880, 460]       # rounded from famfail case (x 10^4)
m = 4; t1, t2 = sum(v1), sum(v2)
subs = list(itertools.product([0, 1], repeat=m))
u1 = {X: F(sum(v1[i] for i in range(m) if X[i]), t1) for X in subs}; u2 = {X: F(sum(v2[i] for i in range(m) if X[i]), t2) for X in subs}
assert len(set(u1.values())) == 16 and len(set(u2.values())) == 16
comp = lambda X: tuple(1 - x for x in X)
order = sorted(subs, key=lambda X: -u1[X]); po = []; best = F(-1)
for X in order:
    if 1 - u2[X] > best: po.append(X); best = 1 - u2[X]
po.sort(key=lambda X: u1[X])
S, Sp = (0, 1, 0, 1), (0, 1, 1, 0)
assert S in po and Sp in po and po.index(Sp) == po.index(S) + 1, po
def rows(Sx):
    T = comp(Sx)
    r = lambda X: [F(sum(v1[i] for i in range(m) if X[i] and Sx[i]), t1), F(sum(v2[i] for i in range(m) if X[i] and Sx[i]), t2),
                   F(sum(v1[i] for i in range(m) if X[i] and T[i]), t1), F(sum(v2[i] for i in range(m) if X[i] and T[i]), t2)]
    Fs = [X for X in subs if u1[X] > u1[Sx]]; Gs = [X for X in subs if u2[X] > u2[comp(Sx)]]
    return r(Sx), r(T), [r(X) for X in Fs], [r(X) for X in Gs]
def certify(Sx, b):
    rS, rT, RF, RG = rows(Sx)
    # Farkas: lamS rS + lamT rT - sum muF rF - sum muG rG >= 0 (componentwise), lamS b + lamT (1-b) - sum muF b - sum muG (1-b) <= -1
    nF, nG = len(RF), len(RG); nv = 2 + nF + nG
    M = np.array([[float(rS[j]), float(rT[j])] + [-float(x[j]) for x in RF] + [-float(x[j]) for x in RG] for j in range(4)])
    obj = np.r_[float(b), float(1 - b), [-float(b)] * nF, [-float(1 - b)] * nG]
    r = linprog(np.zeros(nv), A_ub=np.r_[-M, [obj]], b_ub=np.r_[np.zeros(4), -1], bounds=[(None, None)] * 2 + [(0, None)] * (nF + nG), method='highs')
    if r.status != 0: return False
    z = [F(x).limit_denominator(10**6) for x in r.x]; z = z[:2] + [max(F(0), x) for x in z[2:]]
    comps = [z[0] * rS[j] + z[1] * rT[j] - sum(z[2 + i] * RF[i][j] for i in range(nF)) - sum(z[2 + nF + i] * RG[i][j] for i in range(nG)) for j in range(4)]
    val = z[0] * b + z[1] * (1 - b) - sum(z[2 + i] for i in range(nF)) * b - sum(z[2 + nF + i] for i in range(nG)) * (1 - b)
    return all(c >= 0 for c in comps) and val < 0
for b in [F(54, 100), F(545, 1000), F(55, 100), F(555, 1000)]:
    print('b', b, 'A restricted blocked:', certify(S, b), ' B restricted blocked:', certify(Sp, b))
# true ranges: exact weak prices at b = 11/20 for both (full price space)
def true_ce(Sx, b):
    T = comp(Sx); Fs = [X for X in subs if u1[X] > u1[Sx]]; Gs = [X for X in subs if u2[X] > u2[comp(Sx)]]
    A = [[-x for x in X] for X in Fs] + [[-x for x in X] for X in Gs] + [list(Sx), list(T)]
    bb = [-float(b)] * len(Fs) + [-float(1 - b)] * len(Gs) + [float(b), float(1 - b)]
    r = linprog(np.zeros(m), A_ub=np.array(A, float), b_ub=bb, bounds=[(0, None)] * m, method='highs')
    if r.status != 0: return None
    p = [F(x).limit_denominator(10**6) for x in r.x]
    ok = all(sum(p[i] for i in range(m) if X[i]) >= b for X in Fs) and all(sum(p[i] for i in range(m) if X[i]) >= 1 - b for X in Gs) \
        and sum(p[i] for i in range(m) if Sx[i]) <= b and sum(p[i] for i in range(m) if T[i]) <= 1 - b
    return p if ok else 'float-only'
print('true A at 11/20:', true_ce(S, F(11, 20)), ' true B at 11/20:', true_ce(Sp, F(11, 20)))
