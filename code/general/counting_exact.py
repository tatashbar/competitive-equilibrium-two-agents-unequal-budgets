"""Round 31 exact check (Fractions). Every one-good move (S' = S + x) between consecutive Pareto splits: the proved explicit
points (A: a, s, beta*, s/(1-w2); B: a', s', alpha*, gamma*) together with counting-price points (unit price on K, zero
elsewhere) certify overlap, i.e. max A-point >= min B-point. Counting point checked directly over all bundles."""
import itertools, random, sys
from fractions import Fraction as F
def run(m, trials, seed, clustered):
    rnd = random.Random(seed); cnt = dict(moves=0, value=0, counting=0, fail=0)
    for _ in range(trials):
        if clustered:
            base = [rnd.choice([1000, 1000, 1000, 300, 50]) for _ in range(m)]; perm = base[:]; rnd.shuffle(perm)
            v1 = [b + rnd.randint(-90, 90) for b in base]; v2 = [b + rnd.randint(-90, 90) for b in perm]
            v1 = [max(1, t) for t in v1]; v2 = [max(1, t) for t in v2]
        else:
            v1 = [rnd.randint(1, 10**4) ** rnd.choice([1, 2]) for _ in range(m)]; v2 = [rnd.randint(1, 10**4) ** rnd.choice([1, 2]) for _ in range(m)]
        n1, n2 = sum(v1), sum(v2)
        subs = [frozenset(i for i in range(m) if mask >> i & 1) for mask in range(1 << m)]; M = frozenset(range(m))
        V1 = {X: sum(v1[i] for i in X) for X in subs}; V2 = {X: sum(v2[i] for i in X) for X in subs}
        if len(set(V1.values())) < len(subs) or len(set(V2.values())) < len(subs): continue
        po = [S for S in subs if not any((V1[Y] >= V1[S] and V2[M - Y] >= V2[M - S]) and (V1[Y] > V1[S] or V2[M - Y] > V2[M - S]) for Y in subs)]
        po.sort(key=lambda S: V1[S])
        def counting(S):
            T = M - S; pts = []
            for K in subs:
                if not K: continue
                k1, k2 = len(S & K), len(T & K)
                ok1 = all(len(X & K) >= k1 for X in subs if V1[X] > V1[S]); ok2 = all(len(W & K) >= k2 for W in subs if V2[W] > V2[T])
                if ok1 and ok2: pts.append(F(k1, k1 + k2))
            return pts
        for S, Sp in zip(po, po[1:]):
            if not S or not S <= Sp or Sp == M: continue
            cnt['moves'] += 1; x = next(iter(Sp - S))
            a, s, ap, sp = F(V1[S], n1), F(V2[S], n2), F(V1[Sp], n1), F(V2[Sp], n2); w1, w2 = F(v1[x], n1), F(v2[x], n2)
            Ap = [a, s, sp / (1 + sp - s), s / (1 - w2)]; Bp = [ap, sp, ap / (1 + ap - a), a / (1 - w1)]
            if max(Ap) >= min(Bp): cnt['value'] += 1; continue
            if max(Ap + counting(S)) >= min(Bp + counting(Sp)): cnt['counting'] += 1
            else: cnt['fail'] += 1; print('FAIL', v1, v2, sorted(S), sorted(Sp), flush=True)
    return cnt
for m in range(4, 8):
    for cl in (False, True):
        print(m, 'clustered' if cl else 'random', run(m, {4: 600, 5: 300, 6: 120, 7: 40}[m], 2000 + m + 17 * cl, cl), flush=True)
