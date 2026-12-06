"""Independent checks of claims in the paper, written separately from the programs in general/ and exh/.
Exact rational arithmetic (fractions.Fraction) for every final statement; floating-point linear programs
are used only to find candidates (prices, dual weights), which are then verified exactly.

Run from this folder:  python independent_checks.py [sample_size]
It reads exh/orders4.pkl and exh/orders5.pkl (one weight vector per additive order).
"""
import itertools
import pickle
import random
import sys
from fractions import Fraction as F

import numpy as np
from scipy.optimize import linprog

EXH = sys.argv[2] if len(sys.argv) > 2 else "exh"
SAMPLE = int(sys.argv[1]) if len(sys.argv) > 1 else 2000


# ---------------------------------------------------------------- basic tools
def val(v, mask):
    return sum(v[i] for i in range(len(v)) if mask >> i & 1)


def ind(mask, m):
    return [1 if mask >> i & 1 else 0 for i in range(m)]


def pareto(v1, v2):
    """Pareto optimal splits (agent 1's bundle as a bit mask), sorted by agent 1's value. Exact."""
    m = len(v1)
    full = (1 << m) - 1
    pts = [(val(v1, S), val(v2, full ^ S)) for S in range(1 << m)]
    po = [S for S in range(1 << m)
          if not any(pts[Y][0] >= pts[S][0] and pts[Y][1] >= pts[S][1] and pts[Y] != pts[S] for Y in range(1 << m))]
    return sorted(po, key=lambda S: pts[S][0])


def families(v1, v2, S):
    m = len(v1)
    full = (1 << m) - 1
    T = full ^ S
    return ([X for X in range(1 << m) if val(v1, X) > val(v1, S)],
            [Y for Y in range(1 << m) if val(v2, Y) > val(v2, T)])


def is_ce(p, fam1, fam2, S, r, strict):
    """Exact test: prices p, agent 1's bundle S, budgets r and 1."""
    m = len(p)
    full = (1 << m) - 1
    if min(p) < 0 or val(p, S) > r or val(p, full ^ S) > 1:
        return False
    if strict:
        return all(val(p, X) > r for X in fam1) and all(val(p, Y) > 1 for Y in fam2)
    return all(val(p, X) >= r for X in fam1) and all(val(p, Y) >= 1 for Y in fam2)


def find_ce(fam1, fam2, S, m, r, strict=True):
    """A CE price at ratio r found by a float LP and verified exactly; None if none is found."""
    full = (1 << m) - 1
    A = [ind(S, m) + [0], ind(full ^ S, m) + [0]]
    b = [float(r), 1.0]
    for X in fam1:
        A.append([-t for t in ind(X, m)] + [1]); b.append(-float(r))
    for Y in fam2:
        A.append([-t for t in ind(Y, m)] + [1]); b.append(-1.0)
    res = linprog([0] * m + [-1], A_ub=A, b_ub=b, bounds=[(0, None)] * m + [(None, 1 if strict else 0)], method="highs")
    if res.status != 0 or (strict and res.x[-1] <= 1e-9):
        return None
    for D in (10, 100, 1000, 10 ** 4, 10 ** 6):
        p = [F(float(t)).limit_denominator(D) for t in res.x[:m]]
        if is_ce(p, fam1, fam2, S, r, strict):
            return p
    return None


def share_rows(fam1, fam2, S, m, free=None):
    """Rows G z <= h for z = (p, b), budgets b and 1 - b. If free is a good, its price is fixed at zero."""
    full = (1 << m) - 1
    G = [ind(S, m) + [-1], ind(full ^ S, m) + [1]]
    h = [0, 1]
    for X in fam1:
        G.append([-t for t in ind(X, m)] + [1]); h.append(0)
    for Y in fam2:
        G.append([-t for t in ind(Y, m)] + [-1]); h.append(-1)
    if free is not None:
        row = [0] * (m + 1); row[free] = 1
        G.append(row); h.append(0)
    return G, h


def exact_upper_bound(c, G, h):
    """Exact upper bound on max c.z subject to G z <= h, z >= 0, by a rational dual: lam >= 0, G^T lam >= c."""
    res = linprog([-t for t in c], A_ub=np.array(G, float), b_ub=np.array(h, float),
                  bounds=[(0, None)] * len(c), method="highs")
    assert res.status == 0, res.message
    lam0 = [-t for t in res.ineqlin.marginals]
    for D in (10, 100, 1000, 10 ** 4, 10 ** 6):
        lam = [max(F(float(t)).limit_denominator(D), F(0)) for t in lam0]
        if all(sum(lam[i] * G[i][j] for i in range(len(G))) >= c[j] for j in range(len(c))):
            return sum(lam[i] * h[i] for i in range(len(G)))
    raise RuntimeError("no rational dual found")


def exact_infeasible(G, h):
    """Exact Farkas certificate that {z >= 0, G z <= h} is empty: lam >= 0, G^T lam >= 0, lam.h < 0."""
    n = len(G)
    Gf = np.array([[float(t) for t in row] for row in G])
    hf = np.array([float(t) for t in h])
    res = linprog(hf, A_ub=-Gf.T, b_ub=np.zeros(Gf.shape[1]), bounds=[(0, 1)] * n, method="highs")
    if res.status != 0 or res.fun > -1e-9:
        return False
    for D in (10, 100, 1000, 10 ** 4, 10 ** 6, 10 ** 9):
        lam = [max(F(float(t)).limit_denominator(D), F(0)) for t in res.x]
        if all(sum(lam[i] * G[i][j] for i in range(n)) >= 0 for j in range(len(G[0]))) and \
                sum(lam[i] * h[i] for i in range(n)) < 0:
            return True
    return False


def mask(goods):
    return sum(1 << g for g in goods)


# ---------------------------------------------------------------- 1. additive orders
def load_orders(m):
    X = pickle.load(open(f"{EXH}/orders{m}.pkl", "rb"))
    return [[F(float(t)) for t in x] for x in X]


def upper_sets(x):
    """For each bundle k, the bit mask (over bundles) of the bundles worth strictly more than k. Exact."""
    m = len(x)
    u = [val(x, k) for k in range(1 << m)]
    assert len(set(u)) == 1 << m, "ties"
    order = sorted(range(1 << m), key=lambda k: u[k], reverse=True)
    up = [0] * (1 << m)
    acc = 0
    for k in order:
        up[k] = acc
        acc |= 1 << k
    return tuple(up)


def check_orders():
    known = {4: 14, 5: 516}
    out = {}
    for m in (4, 5):
        X = load_orders(m)
        assert all(all(x[i] > x[i + 1] for i in range(m - 1)) and x[-1] > 0 for x in X)
        ups = [upper_sets(x) for x in X]
        assert len(set(ups)) == len(X) == known[m], (m, len(X), len(set(ups)))
        out[m] = (X, ups)
    print("1. Additive orders: the saved weight vectors give 14 distinct orders for four goods and 516 for five, "
          "all sorted and without ties (exact).")
    return out


# ---------------------------------------------------------------- 2./3. existence at every ratio but one
CACHE = {}


def interval(m, S, U1, U2):
    """Share interval of split S, given agent 1's family U1 and agent 2's family U2 (bit masks over bundles).
    Returns None or (lo, hi, strict_at_lo, strict_at_hi) with lo, hi exact shares whose weak prices were verified."""
    key = (m, S, U1, U2)
    if key in CACHE:
        return CACHE[key]
    fam1 = [k for k in range(1 << m) if U1 >> k & 1]
    fam2 = [k for k in range(1 << m) if U2 >> k & 1]
    G, h = share_rows(fam1, fam2, S, m)
    Gf, hf = np.array(G, float), np.array(h, float)
    # strict feasibility somewhere: maximise eps with every "preferred bundle" row tightened by eps
    Ge = np.hstack([Gf, np.array([[0], [0]] + [[1]] * (len(G) - 2), float)])
    res = linprog([0] * (m + 1) + [-1], A_ub=Ge, b_ub=hf, bounds=[(0, None)] * (m + 1) + [(None, 1)], method="highs")
    if res.status != 0 or res.x[-1] <= 1e-9:
        CACHE[key] = None
        return None
    ends = []
    for sgn in (1, -1):
        res = linprog([0] * m + [sgn], A_ub=Gf, b_ub=hf, bounds=[(0, None)] * (m + 1), method="highs")
        e = F(float(res.x[m])).limit_denominator(20)
        assert abs(float(e) - res.x[m]) < 1e-7, (key, res.x[m])
        ends.append(e)
    lo, hi = ends
    flags = []
    for e in (lo, hi):
        if e in (0, 1):
            flags.append(False)
            continue
        r = e / (1 - e)
        assert find_ce(fam1, fam2, S, m, r, strict=False) is not None, ("weak endpoint not verified", key, e)
        flags.append(find_ce(fam1, fam2, S, m, r, strict=True) is not None)
    if lo < hi:
        mid = (lo + hi) / 2
        assert find_ce(fam1, fam2, S, m, mid / (1 - mid), strict=True) is not None, ("interior not verified", key)
    CACHE[key] = (lo, hi, flags[0], flags[1])
    return CACHE[key]


def failing_shares(m, up1, up2):
    """Shares in (0,1) at which no split is a CE, for the pair of orders (up1, up2). Exact on verified intervals."""
    full = (1 << m) - 1
    ivs = [iv for iv in (interval(m, S, up1[S], up2[full ^ S]) for S in range(1 << m)) if iv]
    pts = sorted({e for iv in ivs for e in iv[:2]} | {F(0), F(1)})
    cand = [(pts[i] + pts[i + 1]) / 2 for i in range(len(pts) - 1)] + [e for e in pts if 0 < e < 1]
    bad = []
    for b in cand:
        ok = any(lo < b < hi or (b == lo and sl) or (b == hi and sh) for lo, hi, sl, sh in ivs)
        if not ok:
            bad.append(b)
    return bad


def relabel(x, perm):
    return [x[perm[i]] for i in range(len(x))]


def check_small(orders):
    reps = {1: [[F(1)]], 2: [[F(2), F(1)]], 3: [[F(4), F(2), F(1)], [F(4), F(3), F(2)]], 4: orders[4][0]}
    for m in (1, 2, 3, 4):
        X = reps[m]
        ups = [upper_sets(x) for x in X]
        assert len(set(ups)) == len(X)
        lab = [upper_sets(relabel(x, p)) for x in X for p in itertools.permutations(range(m))]
        fails = 0
        for u1 in ups:
            for u2 in lab:
                bad = failing_shares(m, u1, u2)
                assert all(b == F(1, 2) for b in bad), (m, bad)
                fails += bool(bad)
        print(f"2. m = {m}: all {len(ups) * len(lab)} pairs of orders checked; a CE exists at every share except 1/2; "
              f"{fails} pairs have none at share 1/2.")


def check_five_sample(orders, n):
    X, ups = orders[5]
    perms = list(itertools.permutations(range(5)))
    rng = random.Random(20261206)
    fails = 0
    for _ in range(n):
        u1 = ups[rng.randrange(len(ups))]
        u2 = upper_sets(relabel(X[rng.randrange(len(X))], perms[rng.randrange(120)]))
        bad = failing_shares(5, u1, u2)
        assert all(b == F(1, 2) for b in bad), bad
        fails += bool(bad)
    print(f"3. m = 5: {n} pairs of orders drawn at random; a CE exists at every share except 1/2 in each; "
          f"{fails} of them have none at share 1/2 (the full count in the paper is 415,080 of 31,950,720, "
          f"that is {415080 / 31950720:.4f}; here {fails / n:.4f}).")


# ---------------------------------------------------------------- 4. the counterexamples of Section 6
def consecutive(v1, v2, S, Sp):
    po = pareto(v1, v2)
    return S in po and po[po.index(S) + 1] == Sp


def check_counterexamples():
    # --- 1: nine goods, no shared price
    v1 = [535600, 422862, 870019, 794428, 649217, 2171, 366685, 432237, 415893]
    v2 = [832729, 632585, 775100, 373071, 41501, 816221, 923667, 632150, 600542]
    m = 9
    full = (1 << m) - 1
    S, Sp = mask([2, 3, 4]), mask([2, 3, 4, 8])
    assert consecutive(v1, v2, S, Sp)
    T, Tp = full ^ S, full ^ Sp
    cert1 = [(8, [2, 4, 7, 8]), (6, [1, 2, 4, 8]), (1, [1, 2, 3, 8]), (10, [0, 3, 4, 8])]
    cert2 = [(11, [1, 3, 5, 6, 7, 8]), (8, [0, 2, 5, 6, 8]), (1, [0, 1, 3, 6, 7, 8]), (1, [0, 1, 3, 5, 7, 8]),
             (1, [0, 1, 2, 5, 6])]
    comb = [0] * m
    for w, goods in cert1:
        U = mask(goods)
        assert val(v1, U) > val(v1, S)
        comb = [comb[i] + w * (ind(Sp, m)[i] - ind(U, m)[i]) for i in range(m)]
    for w, goods in cert2:
        W = mask(goods)
        assert val(v2, W) > val(v2, Tp)
        comb = [comb[i] + w * (ind(T, m)[i] - ind(W, m)[i]) for i in range(m)]
    assert comb == [1] * m
    for S_ in (S, Sp):
        f1, f2 = families(v1, v2, S_)
        for r in (F(1), F(1, 2)):
            assert find_ce(f1, f2, S_, m, r, strict=True) is not None
    ivA = interval(m, S, sum(1 << k for k in families(v1, v2, S)[0]), sum(1 << k for k in families(v1, v2, S)[1]))
    ivB = interval(m, Sp, sum(1 << k for k in families(v1, v2, Sp)[0]), sum(1 << k for k in families(v1, v2, Sp)[1]))
    rat = lambda b: b / (1 - b)
    assert (rat(ivA[0]), rat(ivA[1])) == (F(1, 6), F(6, 5)) and (rat(ivB[0]), rat(ivB[1])) == (F(2, 5), F(7, 4))
    print("4.1 Nine goods: consecutive Pareto optimal splits; the nine-row certificate sums to the all-ones vector, "
          "so no price supports both; each split is a strict CE at ratios 1 and 1/2; the intervals found are "
          "(1/6, 6/5) and (2/5, 7/4), with verified weak prices at the ends.")

    # --- 2: four goods, four-number value prices
    v1 = [665, 4746, 4293, 296]
    v2 = [3286, 3374, 2880, 460]
    m = 4
    full = 15
    S, Sp = mask([1, 3]), mask([1, 2])
    assert consecutive(v1, v2, S, Sp)
    n1, n2 = sum(v1), sum(v2)
    b = F(11, 20)
    for S_, price in ((S, [F(9, 40), F(13, 40), F(9, 40), F(1, 10)]), (Sp, [F(9, 20), F(11, 20), F(0), F(0)])):
        f1, f2 = families(v1, v2, S_)
        assert is_ce([t / (1 - b) for t in price], f1, f2, S_, b / (1 - b), strict=False)
        T_ = full ^ S_
        coef = lambda X: [F(val(v1, X & S_), n1), F(val(v2, X & S_), n2), F(val(v1, X & T_), n1), F(val(v2, X & T_), n2)]
        G = [coef(S_), coef(T_)] + [[-t for t in coef(X)] for X in f1] + [[-t for t in coef(Y)] for Y in f2]
        h = [b, 1 - b] + [-b] * len(f1) + [-(1 - b)] * len(f2)
        assert exact_infeasible(G, h)
    print("4.2 Four goods: consecutive; at share 11/20 the four-number price family is infeasible for both splits "
          "(exact Farkas certificates with nonnegative weights); the printed prices support both as weak CE.")

    # --- 3: packing
    w, t, Xl = [12, 3, 27, 9, 38, 22, 38, 31], 136, [1, 2, 4, 6, 7]
    n = 8
    small = [Z for Z in range(1, 1 << n) if val(w, Z) < t]
    assert val(w, mask(Xl)) >= t
    A = [ind(Z, n) for Z in small]
    res = linprog([-1] * n, A_ub=A, b_ub=[1] * len(A), bounds=[(0, None)] * n, method="highs")
    q = [F(float(x)).limit_denominator(100) for x in res.x]
    assert min(q) >= 0 and all(val(q, Z) <= 1 for Z in small) and sum(q) == F(7, 5)
    ub_free = exact_upper_bound([1] * n, A, [1] * len(A))
    ub_con = exact_upper_bound([1] * n, A + [[-x for x in ind(mask(Xl), n)]], [1] * len(A) + [-1])
    assert ub_free == F(7, 5) and ub_con == F(11, 8), (ub_free, ub_con)
    print("4.3 Packing: the optimum is exactly 7/5 (a packing and a dual of that value); with load at least one on "
          "the set {1,2,4,6,7} it is at most 11/8 (rational dual).")

    # --- 4: six goods, moved good free in both
    v1 = [100618, 69487, 203131, 149114, 191777, 285873]
    v2 = [166201, 144330, 96748, 143700, 233887, 215135]
    m = 6
    S, Sp, x = mask([2, 5]), mask([2, 3, 5]), 3
    assert consecutive(v1, v2, S, Sp)
    c_b = [0] * m + [1]
    f1, f2 = families(v1, v2, S)
    G, h = share_rows(f1, f2, S, m, free=x)
    hiA = exact_upper_bound(c_b, G, h)
    assert is_ce([F(t, 11) for t in (1, 1, 4, 4, 5, 5)], f1, f2, S, F(9, 11), strict=True)
    f1, f2 = families(v1, v2, Sp)
    G, h = share_rows(f1, f2, Sp, m, free=x)
    loB = -exact_upper_bound([-t for t in c_b], G, h)
    assert is_ce([F(t, 77) for t in (20, 20, 20, 20, 37, 23)], f1, f2, Sp, F(9, 11), strict=True)
    assert hiA == F(3, 7) and loB == F(1, 2), (hiA, loB)
    print("4.4 Six goods: consecutive one-good move; with the moved good free, A needs share at most 3/7 and B at "
          "least 1/2 (rational duals); the printed prices make both strict CE at share 9/20.")

    # --- 5: six goods, value or counting shares
    v1 = [64622, 184289, 161865, 151412, 64614, 373198]
    v2 = [70380, 214698, 117096, 160514, 75619, 361692]
    m = 6
    full = 63
    S, Sp, x = mask([0, 2, 5]), mask([0, 2, 4, 5]), 4
    assert consecutive(v1, v2, S, Sp)
    n1, n2 = sum(v1), sum(v2)
    a, s, ap, sp = F(val(v1, S), n1), F(val(v2, S), n2), F(val(v1, Sp), n1), F(val(v2, Sp), n2)
    w1, w2 = F(v1[x], n1), F(v2[x], n2)

    def counting(S_):
        f1, f2 = families(v1, v2, S_)
        T_ = full ^ S_
        out = []
        for K in range(1, 1 << m):
            k1, k2 = bin(S_ & K).count("1"), bin(T_ & K).count("1")
            if all(bin(X & K).count("1") >= k1 for X in f1) and all(bin(Y & K).count("1") >= k2 for Y in f2):
                out.append(F(k1, k1 + k2))
        return out

    hA = max([a, s, sp / (1 + sp - s), s / (1 - w2)] + counting(S))
    lB = min([ap, sp, ap / (1 + ap - a), a / (1 - w1)] + counting(Sp))
    assert hA == F(119937, 200000) and lB == F(664299, 1064614) and hA < lB, (hA, lB)
    f1, f2 = families(v1, v2, S)
    assert is_ce([F(1, 5), F(1, 2), F(2, 5), F(3, 10), F(1, 5), F(9, 10)], f1, f2, S, F(3, 2), strict=True)
    f1, f2 = families(v1, v2, Sp)
    assert is_ce([F(1, 6), F(3, 5), F(2, 7), F(2, 5), F(1, 6), F(6, 7)], f1, f2, Sp, F(3, 2), strict=True)
    print("4.5 Six goods: consecutive one-good move; the largest explicit share for A is 119937/200000 and the "
          "smallest for B is 664299/1064614; the printed prices make both strict CE at share 3/5.")


# ---------------------------------------------------------------- 5. the proved cases on random markets
def check_proved(n_markets=300):
    rng = random.Random(7)
    pairs = used = 0
    for _ in range(n_markets):
        m = rng.choice([3, 4, 5, 6])
        while True:
            v1 = [rng.randrange(1, 1000) for _ in range(m)]
            v2 = [rng.randrange(1, 1000) for _ in range(m)]
            if len({val(v1, X) for X in range(1 << m)}) == 1 << m and len({val(v2, X) for X in range(1 << m)}) == 1 << m:
                break
        n1, n2 = sum(v1), sum(v2)
        full = (1 << m) - 1
        po = pareto(v1, v2)
        # the end splits with the corrected prices of Lemma 4
        f1, f2 = families(v1, v2, 0)
        assert is_ce([F(1, m)] * m, f1, f2, 0, F(1, 2 * m), strict=True)
        f1, f2 = families(v1, v2, full)
        r = F(2 * m)
        assert is_ce([r / m] * m, f1, f2, full, r, strict=True)
        for A, B in zip(po, po[1:]):
            pairs += 1
            a, s, ap, sp = F(val(v1, A), n1), F(val(v2, A), n2), F(val(v1, B), n1), F(val(v2, B), n2)
            fA, fB = families(v1, v2, A), families(v1, v2, B)
            V1 = lambda g: F(v1[g], n1)
            V2 = lambda g: F(v2[g], n2)
            TA, TB = full ^ A, full ^ B
            # Proposition 8 (explicit shares), with prices that also cover the two end splits
            p = [V2(g) * (sp / s) if A >> g & 1 else V2(g) for g in range(m)]
            c = 1 - s
            assert is_ce([t / c for t in p], *fA, A, sp / c, strict=False)
            q = [V1(g) if B >> g & 1 else V1(g) * (1 - a) / (1 - ap) for g in range(m)]
            assert is_ce([t / (1 - a) for t in q], *fB, B, ap / (1 - a), strict=False)
            # Theorem 11 (straddling equal budgets)
            if a < F(1, 2) < sp:
                used += 1
                if a > 0:
                    p = [V1(g) / (2 * a) if A >> g & 1 else V1(g) / (2 * (1 - a)) for g in range(m)]
                else:
                    p = [V1(g) / (2 * (1 - a)) for g in range(m)]
                assert is_ce([2 * t for t in p], *fA, A, F(1), strict=False)
                cp = 1 - sp
                q = [V2(g) / (2 * sp) if B >> g & 1 else (V2(g) / (2 * cp) if cp > 0 else F(0)) for g in range(m)]
                assert is_ce([2 * t for t in q], *fB, B, F(1), strict=False)
            # Lemma 10 and Theorem 15 (one-good moves)
            if A & B == A:
                extra = B ^ A
                assert bin(extra).count("1") == 1
                x = extra.bit_length() - 1
                if a > 0:
                    q = [F(0) if g == x else V1(g) / a for g in range(m)]
                    bud2 = (1 - ap) / a
                    if bud2 > 0:
                        assert is_ce([t / bud2 for t in q], *fB, B, 1 / bud2, strict=False)
                if s > 0:
                    p = [F(0) if g == x else V2(g) / s for g in range(m)]
                    bud2 = (1 - sp) / s
                    if bud2 > 0:
                        assert is_ce([t / bud2 for t in p], *fA, A, 1 / bud2, strict=False)
            # Theorem 12 (a single new good)
            if bin(B).count("1") == 1 and A & B == 0 and a > 0:
                e = B.bit_length() - 1
                g_ = a / (1 + a - ap)
                p = [g_ if g == e else g_ * V1(g) / a for g in range(m)]
                for S_, fam in ((A, fA), (B, fB)):
                    assert is_ce([t / (1 - g_) for t in p], *fam, S_, g_ / (1 - g_), strict=False)
    print(f"5. Proved cases: on {n_markets} random markets with three to six goods ({pairs} consecutive pairs, "
          f"{used} of them straddling equal budgets) the prices of the lemmas and theorems of Sections 2 to 4 "
          "support the splits as stated (exact).")


if __name__ == "__main__":
    orders = check_orders()
    check_small(orders)
    check_counterexamples()
    check_proved()
    check_five_sample(orders, SAMPLE)
    print("All independent checks passed.")
