"""Planar families, both orientations. For a split (S,T) with values (a,s), agent 2's value of T c = 1-s:
 family 1 (T multiples smaller): (z,w)>=0, z(1-a)+w c = 1-b, z a + w s <= b, z v1(U)+w v2(U) >= b for all U agent 1 prefers to S.
 family 2 (S multiples smaller): (x,y)>=0, x a + y s = b, x(1-a)+y c <= 1-b, x v1(W)+y v2(W) >= 1-b for all W agent 2 prefers to T.
Each is a sufficient condition for a CE at b using only planar points (v1(X), v2(X)). Range = union over the two families.
Test whether neighbouring planar ranges meet."""
import numpy as np, sys
from scipy.optimize import linprog
from po import setup, pareto
def fam(u1, u2, k, nb, which, sgn):
    a, s = u1[k], u2[k]; c = 1 - s
    if which == 1:
        F = np.where(u1 > a + 1e-12)[0]
        Aub = [[a, s, -1]] + [[-u1[j], -u2[j], 1] for j in F]; bub = [0] * (1 + len(F)); Aeq = [[1 - a, c, 1]]; beq = [1]
    else:
        G = np.where(u2 > c + 1e-12)[0]          # bundle X given to agent 2 with v2(X) > c
        Aub = [[1 - a, c, 1]] + [[-u1[j], -u2[j], -1] for j in G]; bub = [1] + [-1] * len(G); Aeq = [[a, s, -1]]; beq = [0]
    r = linprog([0, 0, sgn], A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, bounds=[(0, None)] * 2 + [(0, 1)], method='highs')
    return r.x[2] if r.status == 0 else None
def prange(u1, u2, k, nb):
    out = []
    for w in (1, 2):
        lo, hi = fam(u1, u2, k, nb, w, 1), fam(u1, u2, k, nb, w, -1)
        if lo is not None: out.append((lo, hi))
    return out
def meet(I, J): return any(max(i[0], j[0]) <= min(i[1], j[1]) + 1e-9 for i in I for j in J)
if __name__ == '__main__':
    m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
    cnt = fail = 0; ex = []
    for it in range(N):
        v1 = rng.random(m) ** rng.choice([1, 2, 3]); v2 = rng.random(m) ** rng.choice([1, 2, 3])
        _, v1, v2, B, u1, u2 = setup(v1, v2); nb = len(B)
        if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
        P = pareto(u1, u2); R = [prange(u1, u2, k, nb) for k in P]
        for i in range(len(P) - 1):
            cnt += 1
            if not meet(R[i], R[i + 1]): fail += 1; ex.append((np.round(R[i], 4).tolist(), np.round(R[i + 1], 4).tolist()))
    print('m', m, 'pairs', cnt, 'planar (both orientations) fails', fail, ex[:4])
