"""Round 30: the 9-good gain-only pair (S={2,3,4}, S'=S+{8}). Compute Rmin_A = min p(T) over P_A and Rmax_B = max q(T') over P_B,
print optimal p, q (ratio form: agent 1 budget 1) and compare to v1, v2 scalings."""
import numpy as np, itertools
from scipy.optimize import linprog
v1 = np.array([535600, 422862, 870019, 794428, 649217, 2171, 366685, 432237, 415893.]); v2 = np.array([832729, 632585, 775100, 373071, 41501, 816221, 923667, 632150, 600542.])
v1 /= v1.sum(); v2 /= v2.sum(); m = 9
B = np.array(list(itertools.product([0, 1], repeat=m)), float); u1 = B @ v1; u2 = B @ v2
S = np.zeros(m); S[[2, 3, 4]] = 1; Sp = S.copy(); Sp[8] = 1; T = 1 - S; Tp = 1 - Sp
a, s, ap, sp = S @ v1, S @ v2, Sp @ v1, Sp @ v2
print('a s a\' s\'', a, s, ap, sp, 'w1 w2', v1[8], v2[8])
def solve(own, Dlev, Ulev, obj, sgn):
    D = B[(u2 < Dlev - 1e-12) & (B.sum(1) > 0)]; U = B[u1 > Ulev + 1e-12]
    r = linprog(sgn * obj, A_ub=np.r_[D, -U], b_ub=np.r_[np.ones(len(D)), -np.ones(len(U))], A_eq=[own], b_eq=[1], bounds=[(0, None)] * m, method='highs')
    return r
rA = solve(S, s, a, T, 1); rB = solve(Sp, sp, ap, Tp, -1)
print('Rmin_A', rA.fun, 'share', 1 / (1 + rA.fun)); print('p', np.round(rA.x, 4))
print('Rmax_B', -rB.fun, 'share', 1 / (1 - rB.fun)); print('q', np.round(rB.x, 4))
print('v1/a ', np.round(v1 / a, 4)); print('v2/s ', np.round(v2 / s, 4)); print("v1/a'", np.round(v1 / ap, 4)); print("v2/s'", np.round(v2 / sp, 4))
# which constraints tight
for name, r, own, Dlev, Ulev in (('A', rA, S, s, a), ('B', rB, Sp, sp, ap)):
    p = r.x
    D = B[(u2 < Dlev - 1e-12) & (B.sum(1) > 0)]; U = B[u1 > Ulev + 1e-12]
    print(name, 'tight D:', [tuple(np.nonzero(z)[0]) for z in D if abs(z @ p - 1) < 1e-7][:12])
    print(name, 'tight U:', [tuple(np.nonzero(z)[0]) for z in U if abs(z @ p - 1) < 1e-7][:12])
