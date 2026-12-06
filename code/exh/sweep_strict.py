"""Coverage sweep that uses only the certified intervals (no linear program at this step).

For every pair of orders (sorted order for agent 1, labelled order for agent 2) and with the interval ends rounded
to the same rationals that certify.py certifies, it checks:
  (a) the closed intervals of the splits cover [0, infinity): no open gap;
  (b) every end x > 0 lies strictly inside the interval of some split, except possibly x = 1.
A ratio strictly inside a certified interval has a CE (Lemma on intervals), so (a) and (b) give a CE at every
ratio other than 1. Run from the folder that holds up{m}.pkl and tables{m}.pkl.
Usage: python sweep_strict.py m
"""
import pickle
import sys
from collections import Counter
from fractions import Fraction as Fr

import numpy as np

m = int(sys.argv[1])
B, sup, lab = pickle.load(open(f"up{m}.pkl", "rb"))
nb = len(B)
(res,) = pickle.load(open(f"tables{m}.pkl", "rb"))


def q(x):
    """Round an end to the rational with denominator at most 100 (as certify.py does); keep infinities."""
    return float(Fr(float(x)).limit_denominator(100)) if abs(x) < 1e5 else (np.inf if x > 0 else -np.inf)


tabs = []
I1 = np.zeros((nb, len(sup)), int)
I2 = np.zeros((nb, len(lab)), int)
for k, u1s, u2s, tab in res:
    T = np.vectorize(q)(tab)
    T[~np.isfinite(tab[..., 0])] = [np.inf, -np.inf]      # empty interval
    tabs.append(T)
    d1 = {u: i for i, u in enumerate(u1s)}
    d2 = {u: i for i, u in enumerate(u2s)}
    I1[k] = [d1[u] for u in sup[:, k]]
    I2[k] = [d2[u] for u in lab[:, nb - 1 - k]]
E = sorted({x for T in tabs for x in T.reshape(-1) if np.isfinite(x) and x > 0})
print("ends above zero:", [str(Fr(x).limit_denominator(100)) for x in E])
gaps = 0
bad = Counter()
for i in range(len(sup)):
    lo = np.array([tabs[k][I1[k, i], I2[k], 0] for k in range(nb)])
    hi = np.array([tabs[k][I1[k, i], I2[k], 1] for k in range(nb)])
    o = np.argsort(lo, axis=0)
    los = np.take_along_axis(lo, o, 0)
    his = np.take_along_axis(hi, o, 0)
    cm = np.maximum.accumulate(his, axis=0)
    g = ((los[1:] > cm[:-1]) & np.isfinite(los[1:])).any(0) | (los[0] > 0) | np.isfinite(cm[-1])
    gaps += int(g.sum())
    for x in E:
        inside = ((lo < x) & (x < hi)).any(0)
        nbad = int((~inside).sum())
        if nbad:
            bad[Fr(x).limit_denominator(100)] += nbad
print(f"m={m}: pairs {len(sup) * len(lab)}, pairs with an open gap {gaps}")
print("ends that are not strictly inside any interval, with the number of pairs:")
for x in sorted(bad):
    print(f"  {x}: {bad[x]}")
if not bad:
    print("  none")
