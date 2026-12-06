"""Which sub-families of the four-number prices suffice? A family is a mask over (x1,x2 on S; y1,y2 on T) (x = v1/v2 weights).
Range of a split under a list of masks = union of intervals. Report fails per family list."""
import numpy as np, sys, itertools
from scipy.optimize import linprog
from po import setup, pareto
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
def fam(B, v1, v2, u1, u2, k, mask):
    nb = len(B); S = B[k]; T = 1 - S
    F = B[u1 > u1[k] + 1e-12]; G = B[u2 > u2[nb - 1 - k] + 1e-12]
    row = lambda X: np.array([X @ (S * v1), X @ (S * v2), X @ (T * v1), X @ (T * v2)])[list(mask)]
    Aeq = [np.r_[row(S), -1], np.r_[row(T), 1]]; beq = [0, 1]
    Aub = [np.r_[-row(U), 1] for U in F] + [np.r_[-row(W), -1] for W in G]; bub = [0] * len(F) + [-1] * len(G)
    out = []; d = len(mask)
    for sgn in (1, -1):
        r = linprog(np.r_[np.zeros(d), sgn], A_ub=np.array(Aub) if Aub else None, b_ub=bub if Aub else None, A_eq=np.array(Aeq), b_eq=beq,
                    bounds=[(0, None)] * d + [(0, 1)], method='highs')
        if r.status != 0: return None
        out.append(r.x[d])
    return tuple(out)
def meet(I, J): return any(i is not None and j is not None and max(i[0], j[0]) <= min(i[1], j[1]) + 1e-9 for i in I for j in J)
fams = {'pure4': [(0, 2), (0, 3), (1, 2), (1, 3)],
        'Smix': [(0, 1, 2), (0, 1, 3)], 'Tmix': [(0, 2, 3), (1, 2, 3)],
        'oneMix': [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)], 'full': [(0, 1, 2, 3)]}
fails = {k: 0 for k in fams}; cnt = 0
for it in range(N):
    v1 = rng.random(m) ** rng.choice([1, 2, 3]); v2 = rng.random(m) ** rng.choice([1, 2, 3])
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2); cache = {}
    R = {name: [[fam(B, v1, v2, u1, u2, k, mk) for mk in L] for k in P] for name, L in fams.items()}
    for i in range(len(P) - 1):
        cnt += 1
        for name in fams:
            if not meet(R[name][i], R[name][i + 1]): fails[name] += 1
print('m', m, 'pairs', cnt, fails)
