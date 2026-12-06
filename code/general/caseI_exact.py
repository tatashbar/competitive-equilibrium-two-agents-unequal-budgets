"""Exact check of the case-I theorem: for consecutive Pareto splits A=(S,T), B=(S',T') with v1(S) < 1/2 < v2(S'),
p = v1/(2a) on S, v1/(2(1-a)) on T makes A a weak CE at equal budgets, and q = v2/(2s') on S', v2/(2c') on T' does for B.
Integer values, Fraction arithmetic over all bundles."""
import itertools, random, sys
from fractions import Fraction as F
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); random.seed(seed)
subs = list(itertools.product([0, 1], repeat=m)); tested = 0
def val(v, X): return sum(v[i] for i in range(m) if X[i])
for it in range(N):
    v1 = [random.randint(1, 10**6) for _ in range(m)]; v2 = [random.randint(1, 10**6) for _ in range(m)]
    t1, t2 = sum(v1), sum(v2)
    u1 = {X: F(val(v1, X), t1) for X in subs}; u2 = {X: F(val(v2, X), t2) for X in subs}
    if len(set(u1.values())) < len(subs) or len(set(u2.values())) < len(subs): continue
    comp = lambda X: tuple(1 - x for x in X)
    order = sorted(subs, key=lambda X: -u1[X]); po = []; best = F(-1)
    for X in order:
        if 1 - u2[X] > best: po.append(X); best = 1 - u2[X]
    po.sort(key=lambda X: u1[X])
    for S, Sp in zip(po, po[1:]):
        a, sp = u1[S], u2[Sp]
        if not (a < F(1, 2) < sp): continue
        tested += 1; c = 1 - u2[S]; cp = 1 - sp; T = comp(S); Tp = comp(Sp)
        p = [F(v1[i], t1) / (2 * a) if S[i] else F(v1[i], t1) / (2 * (1 - a)) for i in range(m)]
        q = [F(v2[i], t2) / (2 * sp) if Sp[i] else F(v2[i], t2) / (2 * cp) for i in range(m)]
        h = F(1, 2)
        assert val(p, S) == h and val(p, T) == h and val(q, Sp) == h and val(q, Tp) == h
        for X in subs:
            if u1[X] > a: assert val(p, X) >= h, ('A F', S, X)
            if u2[X] > c: assert val(p, X) >= h, ('A G', S, X)
            if u1[X] > u1[Sp]: assert val(q, X) >= h, ('B F', Sp, X)
            if u2[X] > cp: assert val(q, X) >= h, ('B G', Sp, X)
print('m', m, 'case-I pairs checked exactly:', tested, 'all pass')
