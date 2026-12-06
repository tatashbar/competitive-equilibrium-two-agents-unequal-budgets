"""Exact check: single-new-good neighbours (S={e} later, e not in S). One price p = b v1/a off e, p_e = b, b = gamma* = a/(1+a-a'), supports BOTH A=(S,T) and B=({e},M-e). Fraction arithmetic, all bundles.
b = gamma* = a/(1+a-a'). Then A=(S,T) is a weak equilibrium: every bundle agent 1 strictly prefers to S costs >= b, every
bundle agent 2 strictly prefers to T costs >= 1-b. Integer values, Fraction arithmetic, all 2^m bundles."""
import itertools, random, sys, collections
from fractions import Fraction as F
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); random.seed(seed); c = collections.Counter()
for it in range(N):
    v1 = [random.randint(1, 60) ** random.choice([1, 2]) for _ in range(m)]; v2 = [random.randint(1, 60) ** random.choice([1, 2]) for _ in range(m)]
    t1, t2 = sum(v1), sum(v2); v1 = [F(x, t1) for x in v1]; v2 = [F(x, t2) for x in v2]
    bund = list(itertools.product([0, 1], repeat=m)); u1 = {B: sum(x for x, b in zip(v1, B) if b) for B in bund}; u2 = {B: sum(x for x, b in zip(v2, B) if b) for B in bund}
    if len(set(u1.values())) < len(bund) or len(set(u2.values())) < len(bund): continue
    srt = sorted(bund, key=lambda B: -u1[B]); po = []; best = F(-1)
    for B in srt:
        if 1 - u2[B] > best: po.append(B); best = 1 - u2[B]
    po.sort(key=lambda B: u1[B])
    for S, Sp in zip(po, po[1:]):
        if sum(Sp) != 1 or sum(S) == 0 or any(x and y for x, y in zip(S, Sp)): continue
        e = Sp.index(1); a, ap = u1[S], u1[Sp]; b = a / (1 + a - ap)
        p = [b * v1[j] / a if j != e else 1 - b * (1 - ap) / a for j in range(m)]
        assert sum(p[j] for j in range(m) if S[j]) == b and sum(p) == 1
        cost = lambda B: sum(x for x, y in zip(p, B) if y)
        ok = all(cost(B) >= b for B in bund if u1[B] > a) and all(cost(B) >= 1 - b for B in bund if u2[B] > 1 - u2[S]) and min(p) >= 0
        okB = all(cost(B_) >= b for B_ in bund if u1[B_] > ap) and all(cost(B_) >= 1 - b for B_ in bund if u2[B_] > 1 - u2[Sp]) and p[e] == b
        c["single pairs"] += 1; c["A weak CE at gamma*"] += ok; c["B weak CE at gamma*, same price"] += okB; c["both"] += ok and okB
print('m', m, dict(c))
