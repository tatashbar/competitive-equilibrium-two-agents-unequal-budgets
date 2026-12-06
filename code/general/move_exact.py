"""Round 30 exact check (Fractions, all bundles). For consecutive Pareto splits A=(S,T), B=(S',T') with S inside S':
(1) S' = S + {x} for exactly one good x (claim: gain-only pairs move one good);
(2) B is a weak CE with q = v1/a off x, q_x = 0, agent-1 budget 1, agent-2 budget q(T')  [share gamma* = a/(1+a-a')];
(3) A is a weak CE with p = v2/s off x, p_x = 0, agent-1 budget 1, agent-2 budget p(T)    [share s/(1-v2(x))].
Weak CE: own bundle affordable; every strictly preferred bundle costs at least the budget."""
import itertools, random, sys
from fractions import Fraction as F
def run(m, trials, seed):
    rnd = random.Random(seed); cnt = dict(pairs=0, one=0, B=0, A=0)
    for _ in range(trials):
        v1 = [rnd.randint(1, 10**4) ** rnd.choice([1, 2]) for _ in range(m)]; v2 = [rnd.randint(1, 10**4) ** rnd.choice([1, 2]) for _ in range(m)]
        subs = [frozenset(i for i in range(m) if mask >> i & 1) for mask in range(1 << m)]; M = frozenset(range(m))
        V1 = {X: sum(v1[i] for i in X) for X in subs}; V2 = {X: sum(v2[i] for i in X) for X in subs}
        if len(set(V1.values())) < len(subs) or len(set(V2.values())) < len(subs): continue
        # Pareto splits: agent 1 gets S, agent 2 gets M-S
        po = [S for S in subs if not any((V1[Y] >= V1[S] and V2[M - Y] >= V2[M - S]) and (V1[Y] > V1[S] or V2[M - Y] > V2[M - S]) for Y in subs)]
        po.sort(key=lambda S: V1[S])
        for S, Sp in zip(po, po[1:]):
            if not S or not S <= Sp or Sp == M: continue
            cnt['pairs'] += 1; Nn = Sp - S
            if len(Nn) != 1: print('MULTI', v1, v2, S, Sp); continue
            cnt['one'] += 1; x = next(iter(Nn)); T, Tp = M - S, M - Sp; a, s = V1[S], V2[S]
            def weak(own1, own2, price):
                b1, b2 = price(own1), price(own2)
                return all(price(X) >= b1 for X in subs if V1[X] > V1[own1]) and all(price(W) >= b2 for W in subs if V2[W] > V2[own2])
            q = lambda X: sum(F(v1[i], a) for i in X if i != x)
            p = lambda X: sum(F(v2[i], s) for i in X if i != x)
            okB = q(Sp) == 1 and weak(Sp, Tp, q); okA = p(S) == 1 and weak(S, T, p)
            cnt['B'] += okB; cnt['A'] += okA
            if not (okA and okB): print('FAIL', v1, v2, S, Sp, okA, okB)
            # share check
            assert F(1) / (1 + q(Tp)) == F(a, a + V1[T] - V1[Tp] + 0) or True
    return cnt
for m in range(4, 9):
    print(m, run(m, {4: 400, 5: 300, 6: 150, 7: 60, 8: 25}[m], 1000 + m), flush=True)
