"""Exact check of the mirror theorem: neighbours A=(S,T), B=(S',T') with agent 2's earlier bundle a single good, T={f}, f not
in T'. Agent 2's budget beta = c'/(1+c'-c) (c=v2(T), c'=v2(T')), price q = beta v2/c' off f, q_f = beta. Both A and B weak CE."""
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
        T = tuple(1 - x for x in S); Tp = tuple(1 - x for x in Sp)
        if sum(T) != 1 or sum(Tp) == 0 or any(x and y for x, y in zip(T, Tp)): continue
        f = T.index(1); cc, cp = u2[T], u2[Tp]; beta = cp / (1 + cp - cc); b = 1 - beta
        q = [beta * v2[j] / cp if j != f else beta for j in range(m)]
        cost = lambda B: sum(x for x, y in zip(q, B) if y)
        assert sum(q) == 1
        okA = cost(S) == b and all(cost(X) >= b for X in bund if u1[X] > u1[S]) and all(cost(X) >= beta for X in bund if u2[X] > cc)
        okB = cost(Sp) == b and all(cost(X) >= b for X in bund if u1[X] > u1[Sp]) and all(cost(X) >= beta for X in bund if u2[X] > cp)
        c['mirror pairs'] += 1; c['both clear'] += okA and okB
print('m', m, dict(c))
