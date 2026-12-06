import numpy as np, itertools
from po import *
v1 = np.array([10, 697, 209, 2202, 714, 371, 15], float); v2 = np.array([50, 235, 52, 6593, 6482, 38, 170], float)
m, v1n, v2n, B, u1, u2 = setup(v1, v2); nb = len(B)
po = pareto(u1, u2)
print('PO count', len(po))
for k in range(nb):
    I = lp_interval(B, u1, u2, k)
    if I and I[1] > 0.40 and I[0] < 0.55: print(k, B[k].astype(int), 'PO' if k in po else '  ', np.round(I, 5), 'a=%.4f c=%.4f' % (u1[k], u2[nb-1-k]))
