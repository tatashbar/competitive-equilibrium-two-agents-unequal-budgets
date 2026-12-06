"""Joint switching test: for consecutive frontier splits A, B, is there ONE price vector p and ONE budget r at which both
A and B satisfy the weak equilibrium conditions? (If so, adjacent overlap follows.)"""
import numpy as np, sys
from scipy.optimize import linprog
from po import *
def rows(B, u1, u2, k, m):
    nb = len(B); S = B[k]; Sc = 1 - S; comp = nb - 1 - k
    b1 = B[u1 > u1[k] + 1e-12]; b2 = B[u2 > u2[comp] + 1e-12]
    A = [np.r_[S, -1], np.r_[Sc, 0]] + [np.r_[-T, 1] for T in b1] + [np.r_[-T, 0] for T in b2]   # vars p (m), r
    b = [0, 1] + [0] * len(b1) + [-1] * len(b2)
    return A, b
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); st = dict(pairs=0, joint=0, nojoint=0); ex = []
for n in range(N):
    sd = rng.choice([0.6, 1.2, 2.0])
    _, v1, v2, B, u1, u2 = setup(np.exp(rng.normal(0, sd, m)), np.exp(rng.normal(0, sd, m)))
    po = pareto(u1, u2)
    for ka, kb in zip(po, po[1:]):
        A1, b1 = rows(B, u1, u2, ka, m); A2, b2 = rows(B, u1, u2, kb, m)
        rs = linprog(np.zeros(m + 1), A_ub=np.array(A1 + A2, float), b_ub=np.array(b1 + b2, float), bounds=[(0, None)] * (m + 1), method='highs')
        st['pairs'] += 1
        if rs.status == 0: st['joint'] += 1
        else:
            st['nojoint'] += 1
            if len(ex) < 2: ex.append((lp_interval(B, u1, u2, ka), lp_interval(B, u1, u2, kb)))
print(f'm={m}:', st, ex)
