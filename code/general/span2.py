"""Two-parameter families: V1 (p = x v1 on S, z v1 on T) and V2 (p = y v2 on S, w v2 on T). Range of a split = union of the
two families' intervals. Test whether neighbouring splits' restricted ranges still meet."""
import numpy as np, sys
from scipy.optimize import linprog
from po import setup, pareto
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
def fam(B, v, u1, u2, k):
    nb = len(B); S = B[k]; T = 1 - S
    F = B[u1 > u1[k] + 1e-12]; G = B[u2 > u2[nb - 1 - k] + 1e-12]
    row = lambda X: np.array([X @ (S * v), X @ (T * v)])
    Aeq = [np.r_[row(S), -1], np.r_[row(T), 1]]; beq = [0, 1]
    Aub = [np.r_[-row(U), 1] for U in F] + [np.r_[-row(W), -1] for W in G]; bub = [0] * len(F) + [-1] * len(G)
    out = []
    for sgn in (1, -1):
        r = linprog(np.r_[0, 0, sgn], A_ub=np.array(Aub) if Aub else None, b_ub=bub if Aub else None, A_eq=np.array(Aeq), b_eq=beq,
                    bounds=[(0, None)] * 2 + [(0, 1)], method='highs')
        if r.status != 0: return None
        out.append(r.x[2])
    return tuple(out)
def meet(I, J):
    return any(i is not None and j is not None and max(i[0], j[0]) <= min(i[1], j[1]) + 1e-9 for i in I for j in J)
cnt = fail = 0; ex = []
for it in range(N):
    v1 = rng.random(m) ** rng.choice([1, 2, 3]); v2 = rng.random(m) ** rng.choice([1, 2, 3])
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2); R = [(fam(B, v1, u1, u2, k), fam(B, v2, u1, u2, k)) for k in P]
    for i in range(len(P) - 1):
        cnt += 1
        if not meet(R[i], R[i + 1]):
            fail += 1; ex.append((R[i], R[i + 1], round(u1[P[i]], 3), round(u2[P[i + 1]], 3)))
print('m', m, 'pairs', cnt, 'two-family meet fails', fail)
for e in ex[:4]: print(e)
