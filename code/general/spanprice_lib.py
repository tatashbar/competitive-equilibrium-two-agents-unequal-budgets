"""Restricted prices: p = x v1 + y v2 on the split's first bundle, z v1 + w v2 on the second (4 parameters).
Compute the restricted range of each split (share units) by LP over (x,y,z,w,b) and test whether restricted ranges of
neighbouring splits still overlap. If they always do, overlap reduces to 2-D geometry of the bundle value points."""
import numpy as np, sys
from scipy.optimize import linprog
from po import setup, pareto, lp_interval
sh = lambda r: r / (1 + r)
def rng_span(B, v1, v2, u1, u2, k):
    nb = len(B); S = B[k]; T = 1 - S
    F = B[u1 > u1[k] + 1e-12]; G = B[u2 > u2[nb - 1 - k] + 1e-12]
    f = lambda X, Y: np.array([X @ (Y * v1), X @ (Y * v2)])   # values of X restricted to region Y
    # vars x,y,z,w,b ; p(X) = x v1(X∩S) + y v2(X∩S) + z v1(X∩T) + w v2(X∩T)
    row = lambda X: np.r_[f(X, S), f(X, T)]
    Aeq = [np.r_[row(S), -1], np.r_[row(T), 1]]; beq = [0, 1]
    Aub = [np.r_[-row(U), 1] for U in F] + [np.r_[-row(W), -1] for W in G]; bub = [0] * len(F) + [-1] * len(G)
    out = []
    for sgn in (1, -1):
        r = linprog(np.r_[0, 0, 0, 0, sgn], A_ub=np.array(Aub) if Aub else None, b_ub=bub if Aub else None, A_eq=np.array(Aeq), b_eq=beq,
                    bounds=[(0, None)] * 4 + [(0, 1)], method='highs')
        if r.status != 0: return None
        out.append(r.x[4])
    return out
