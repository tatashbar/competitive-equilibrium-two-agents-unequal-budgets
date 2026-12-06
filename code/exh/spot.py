"""Independent spot check: random strict additive pairs, CE existence at exact special ratios r."""
import numpy as np, itertools, sys
from fractions import Fraction as Fr
from scipy.optimize import linprog
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
B = np.array(list(itertools.product([0, 1], repeat=m)), float)
def ce_exists(v1, v2, r):
    u1, u2 = B @ v1, B @ v2
    for S in B:
        Sc = 1 - S; A = [np.r_[S, 0], np.r_[Sc, 0]]; b = [r, 1]
        A += [np.r_[-T, 1] for T in B[u1 > S @ v1 + 1e-12]]; b += [-r] * int((u1 > S @ v1 + 1e-12).sum())
        A += [np.r_[-T, 1] for T in B[u2 > Sc @ v2 + 1e-12]]; b += [-1] * int((u2 > Sc @ v2 + 1e-12).sum())
        rs = linprog(np.r_[np.zeros(m), -1], A_ub=np.array(A), b_ub=np.array(b, float), bounds=[(0, None)]*m + [(None, 1)], method='highs')
        if rs.status == 0 and rs.x[m] > 1e-9: return True
    return False
R = sorted({Fr(a, b) for a in range(1, m+1) for b in range(1, m+1)} | {Fr(7, 3), Fr(11, 4), Fr(13, 10)})
fails = {}
for n in range(N):
    v1 = np.exp(rng.normal(0, 1.5, m)); v2 = np.exp(rng.normal(0, 1.5, m)) if n % 3 else v1 * np.exp(rng.normal(0, .1, m))
    for r in R:
        if not ce_exists(v1, v2, float(r)): fails[r] = fails.get(r, 0) + 1
print(f'm={m}, {N} random pairs, ratios tested {len(R)}; failures by ratio:', {str(k): v for k, v in fails.items()})
