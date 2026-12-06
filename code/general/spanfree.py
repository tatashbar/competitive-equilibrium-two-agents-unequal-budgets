"""Span family with signed weights: p = x1 v1 + x2 v2 on S, y1 v1 + y2 v2 on T, weights of any sign, p(g) >= 0 for every good.
Test neighbour overlap of restricted ranges; also re-test the famfail cases."""
import numpy as np, sys, pickle
from scipy.optimize import linprog
from po import setup, pareto, lp_interval
def rng_free(B, v1, v2, u1, u2, k):
    nb = len(B); S = B[k]; T = 1 - S; m = B.shape[1]
    F = B[u1 > u1[k] + 1e-12]; G = B[u2 > u2[nb - 1 - k] + 1e-12]
    row = lambda X: np.array([X @ (S * v1), X @ (S * v2), X @ (T * v1), X @ (T * v2)])
    Aeq = [np.r_[row(S), -1], np.r_[row(T), 1]]; beq = [0, 1]
    good = [np.eye(m)[g] for g in range(m)]
    Aub = [np.r_[-row(U), 1] for U in F] + [np.r_[-row(W), -1] for W in G] + [np.r_[-row(e), 0] for e in good]
    bub = [0] * len(F) + [-1] * len(G) + [0] * m
    out = []
    for sgn in (1, -1):
        r = linprog(np.r_[0, 0, 0, 0, sgn], A_ub=np.array(Aub), b_ub=bub, A_eq=np.array(Aeq), b_eq=beq,
                    bounds=[(None, None)] * 4 + [(0, 1)], method='highs')
        if r.status != 0: return None
        out.append(r.x[4])
    return tuple(out)
if __name__ == '__main__':
    m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
    cnt = fail = 0
    for it in range(N):
        v1 = rng.random(m) ** rng.choice([1, 2, 3]); v2 = rng.random(m) ** rng.choice([1, 2, 3])
        _, v1, v2, B, u1, u2 = setup(v1, v2)
        if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
        P = pareto(u1, u2); R = [rng_free(B, v1, v2, u1, u2, k) for k in P]
        for i in range(len(P) - 1):
            cnt += 1
            if R[i] is None or R[i + 1] is None or R[i][1] < R[i + 1][0] - 1e-9: fail += 1; print('fail', R[i], R[i + 1], flush=True)
    print('m', m, 'pairs', cnt, 'signed-span fails', fail)
