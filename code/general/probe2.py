import numpy as np, itertools
from fractions import Fraction as F
from exactcover import Market
v1 = [10, 697, 209, 2202, 714, 371, 15]; v2 = [50, 235, 52, 6593, 6482, 38, 170]; m = 7
Bm = np.array(list(itertools.product([0, 1], repeat=m)), dtype=np.int64); s1 = Bm @ np.array(v1); s2 = Bm @ np.array(v2)
M = Market(m, v1, v2, Bm, s1, s2)
for k in (32, 34, 50):
    print(k, [M.solve(k, r, st) is not None for r, st in ((F(0), False), (F(1, 3), True), (F(2, 3), False), (F(1, 2), False), (F(47, 100), True))])
