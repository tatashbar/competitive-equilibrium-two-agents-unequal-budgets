"""Planar sufficient conditions. A=(S,T) is a CE at b if some (z,w)>=0 has z(1-a)+w c = 1-b, z a + w s <= b and
z v1(U) + w v2(U) >= b for every bundle U agent 1 prefers to S (price z v1 + w v2 on T, larger multiples on S).
B=(S',T') is a CE at b if some (x,y)>=0 has x a' + y s' = b, x(1-a') + y c' <= 1-b and x v1(W) + y v2(W) >= 1-b for every
bundle W agent 2 prefers to T'. Both only use the planar points (v1(X), v2(X)). Test hi_A(plane) >= lo_B(plane)."""
import numpy as np, sys
from scipy.optimize import linprog
from po import setup, pareto
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
def hiA(u1, u2, k, nb):
    a, s = u1[k], u2[k]; c = 1 - s; F = np.where(u1 > a + 1e-12)[0]
    Aub = [[a, s, -1]] + [[-u1[j], -u2[j], 1] for j in F]; bub = [0] * (1 + len(F))
    r = linprog([0, 0, -1], A_ub=Aub, b_ub=bub, A_eq=[[1 - a, c, 1]], b_eq=[1], bounds=[(0, None)] * 2 + [(0, 1)], method='highs')
    return r.x[2] if r.status == 0 else -1
def loB(u1, u2, k, nb):
    ap, sp = u1[k], u2[k]; cp = 1 - sp; G = np.where(u2 > u2[nb - 1 - k] + 1e-12)[0]   # W with v2(W) > c'
    Aub = [[1 - ap, cp, 1]] + [[-u1[j], -u2[j], -1] for j in G]; bub = [1] + [-1] * len(G)
    r = linprog([0, 0, 1], A_ub=Aub, b_ub=bub, A_eq=[[ap, sp, -1]], b_eq=[0], bounds=[(0, None)] * 2 + [(0, 1)], method='highs')
    return r.x[2] if r.status == 0 else 2
cnt = fail = 0; ex = []
for it in range(N):
    v1 = rng.random(m) ** rng.choice([1, 2, 3]); v2 = rng.random(m) ** rng.choice([1, 2, 3])
    _, v1, v2, B, u1, u2 = setup(v1, v2); nb = len(B)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2)
    for i in range(len(P) - 1):
        cnt += 1; h = hiA(u1, u2, P[i], nb); l = loB(u1, u2, P[i + 1], nb)
        if h < l - 1e-9: fail += 1; ex.append((round(h, 4), round(l, 4), round(u1[P[i]], 3), round(u2[P[i]], 3), round(u1[P[i + 1]], 3), round(u2[P[i + 1]], 3)))
print('m', m, 'pairs', cnt, 'planar fails', fail, ex[:6])
