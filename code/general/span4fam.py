"""Four 2-parameter families: on S use v_i, on T use v_j, (i,j) in {1,2}^2. Range = union. Test neighbour meet."""
import numpy as np, sys
from scipy.optimize import linprog
from po import setup, pareto
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
def fam(B, vs, vt, u1, u2, k):
    nb = len(B); S = B[k]; T = 1 - S
    F = B[u1 > u1[k] + 1e-12]; G = B[u2 > u2[nb - 1 - k] + 1e-12]
    row = lambda X: np.array([X @ (S * vs), X @ (T * vt)])
    Aeq = [np.r_[row(S), -1], np.r_[row(T), 1]]; beq = [0, 1]
    Aub = [np.r_[-row(U), 1] for U in F] + [np.r_[-row(W), -1] for W in G]; bub = [0] * len(F) + [-1] * len(G)
    out = []
    for sgn in (1, -1):
        r = linprog(np.r_[0, 0, sgn], A_ub=np.array(Aub) if Aub else None, b_ub=bub if Aub else None, A_eq=np.array(Aeq), b_eq=beq,
                    bounds=[(0, None)] * 2 + [(0, 1)], method='highs')
        if r.status != 0: return None
        out.append(r.x[2])
    return tuple(out)
def meet(I, J): return any(i is not None and j is not None and max(i[0], j[0]) <= min(i[1], j[1]) + 1e-9 for i in I for j in J)
cnt = fail = 0; used = {}
for it in range(N):
    v1 = rng.random(m) ** rng.choice([1, 2, 3]); v2 = rng.random(m) ** rng.choice([1, 2, 3])
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2); V = {1: v1, 2: v2}
    R = [[fam(B, V[i], V[j], u1, u2, k) for i in (1, 2) for j in (1, 2)] for k in P]
    for i in range(len(P) - 1):
        cnt += 1
        if not meet(R[i], R[i + 1]): fail += 1
print('m', m, 'pairs', cnt, 'four pure families fail', fail)
