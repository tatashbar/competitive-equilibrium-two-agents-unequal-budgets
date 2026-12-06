"""Exact check of Lemmas A (combination prices), B (one-agent prices with slack) and C (pivot) with integer values and fractions:
build the prices the proofs prescribe at random rational budgets inside the claimed ranges and brute-force every CE condition."""
import itertools, random
from fractions import Fraction as F
random.seed(5)
def is_ce(m, v1, v2, S, p, b1, b2):
    T = [j for j in range(m) if j not in S]
    V = lambda v, X: sum(v[j] for j in X); P = lambda X: sum(p[j] for j in X)
    if P(S) > b1 or P(T) > b2 or min(p) < 0: return False
    for k in range(m + 1):
        for U in itertools.combinations(range(m), k):
            if V(v1, U) > V(v1, S) and P(U) <= b1: return False
            if V(v2, U) > V(v2, T) and P(U) <= b2: return False
    return True
def gen(m):
    while True:
        v1 = [random.randint(1, 60) for _ in range(m)]; v2 = [random.randint(1, 60) for _ in range(m)]
        s1 = {sum(v1[j] for j in U) for k in range(m+1) for U in itertools.combinations(range(m), k)}
        s2 = {sum(v2[j] for j in U) for k in range(m+1) for U in itertools.combinations(range(m), k)}
        if len(s1) == 2**m and len(s2) == 2**m: return v1, v2      # strict: no two bundles tie
def pareto(m, v1, v2):
    alls = [tuple(U) for k in range(m+1) for U in itertools.combinations(range(m), k)]
    pts = {S: (sum(v1[j] for j in S), sum(v2[j] for j in range(m) if j not in S)) for S in alls}
    return [S for S in alls if not any(pts[X][0] >= pts[S][0] and pts[X][1] >= pts[S][1] and pts[X] != pts[S] for X in alls)], pts
okA = okB = okC = 0; badA = badB = badC = 0
for trial in range(120):
    m = random.choice([4, 5, 6]); v1, v2 = gen(m); n1, n2 = F(sum(v1)), F(sum(v2))
    po, pts = pareto(m, v1, v2)
    vals1 = sorted({sum(v1[j] for j in U) for k in range(m+1) for U in itertools.combinations(range(m), k)})
    for S in po:
        a, c = F(pts[S][0]) / n1, F(pts[S][1]) / n2
        if not (0 < a < 1 and 0 < c < 1): continue
        # Lemma A: random alpha in [0,1], p = alpha v1/n1 + (1-alpha) v2/n2, budgets = spend
        al = F(random.randint(0, 20), 20); p = [al * F(v1[j]) / n1 + (1 - al) * F(v2[j]) / n2 for j in range(m)]
        b1 = sum(p[j] for j in S); b2 = sum(p) - b1
        if b2 > 0:
            if is_ce(m, v1, v2, S, p, b1, b2): okA += 1
            else: badA += 1
        # Lemma B: r in [a/(1-a), a+/(1-a)), prices gamma*v1/n1 with gamma = (1-b)/(1-a)
        ap = min(F(x) / n1 for x in vals1 if F(x) / n1 > a); lo, hi = a / (1 - a), ap / (1 - a)
        r = lo + (hi - lo) * F(random.randint(0, 99), 100); bb = r / (1 + r); g = (1 - bb) / (1 - a)
        p = [g * F(v1[j]) / n1 for j in range(m)]
        if is_ce(m, v1, v2, S, p, bb, 1 - bb): okB += 1
        else: badB += 1
        # Lemma C: pivot g in S with v1(T) < v1(g); reduced CE = (S\g, T) with agent 1 getting nothing extra:
        T = [j for j in range(m) if j not in S]
        for gg in S:
            if sum(v1[j] for j in T) < v1[gg] and len(S) == 1:
                # reduced market M\g with (empty, T): prices equal 1/len(T) each (agent 2 spends 1), r' tiny
                rp = F(1, 1000 * m); p = [F(1, len(T)) if j in T else 0 for j in range(m)]
                rr = rp + 1 + F(random.randint(1, 50), 10); p[gg] = rr - rp
                if is_ce(m, v1, v2, S, p, rr, 1): okC += 1
                else: badC += 1
print(f'Lemma A exact checks: {okA} pass, {badA} fail; Lemma B: {okB} pass, {badB} fail; Lemma C (single-good pivot): {okC} pass, {badC} fail')
