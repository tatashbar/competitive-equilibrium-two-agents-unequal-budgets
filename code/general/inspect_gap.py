import numpy as np, sys
from po import *
from combslack import cs_intervals
from scipy.optimize import linprog
m, N, seed = 5, 300, 1; rng = np.random.default_rng(seed); alphas = np.linspace(0, 1, 401); shown = 0
for n in range(N):
    m_, v1, v2, B, u1, u2 = setup(np.exp(rng.normal(0, 1.2, m)), np.exp(rng.normal(0, 1.2, m)))
    po = pareto(u1, u2); iv = cs_intervals(B, u1, u2, po, alphas)
    g = [x for x in gaps([(a, b) for a, b, _, _ in iv]) if x[1] - x[0] > 1e-6]
    if not g: continue
    shown += 1
    if shown > 3: break
    r = float(np.mean(g[0])); print(f'\npair {n}: v1={np.round(v1,3).tolist()} v2={np.round(v2,3).tolist()} uncovered by simple prices: {np.round(g,3).tolist()}, test r={r:.3f}')
    print(' frontier (S, a=v1(S), c=v2(rest)):', [(''.join(map(str, B[k].astype(int))), round(u1[k], 3), round(u2[len(B)-1-k], 3)) for k in po])
    for k in po:
        L = lp_interval(B, u1, u2, k)
        if L and L[0] < r < L[1]:
            S = B[k]; Sc = 1 - S; comp = len(B) - 1 - k
            b1 = B[u1 > u1[k] + 1e-12]; b2 = B[u2 > u2[comp] + 1e-12]
            A = [np.r_[S, 0], np.r_[Sc, 0]] + [np.r_[-T, 1] for T in b1] + [np.r_[-T, 1] for T in b2]; bb = [r, 1] + [-r] * len(b1) + [-1] * len(b2)
            rs = linprog(np.r_[np.zeros(m), -1], A_ub=np.array(A), b_ub=np.array(bb, float), bounds=[(0, None)]*m + [(None, 1)], method='highs')
            p = rs.x[:m]
            print(f'  CE allocation {"".join(map(str, S.astype(int)))} interval {np.round(L,3)}; prices {np.round(p,3).tolist()}; p/v1 {np.round(p/v1,2).tolist()} p/v2 {np.round(p/v2,2).tolist()}; spend {p@S:.3f}/{r:.3f}, {p@Sc:.3f}/1')
