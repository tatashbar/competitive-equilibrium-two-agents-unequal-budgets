"""Exact check of the one seven-good market that the saved log exactB7.txt reports as 'UNCOVERED INTERVAL 326/729 1/2'.

For every Pareto optimal split the range of budget ratios is found by a float LP, the ends are rounded to
rationals, and then exact arithmetic checks: weak CE prices at both rational ends and strict CE prices at an
interior point. By convexity (Lemma on intervals) the split is then a strict CE on the whole open interval.
Finally the union of these certified open intervals, plus strict CE prices checked at single points, must cover
the window. Usage: python check_market7.py
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = [sys.argv[0], "0", "exh"]
from fractions import Fraction as F
from scipy.optimize import linprog
import independent_checks as ic

v1 = [10, 697, 209, 2202, 714, 371, 15]
v2 = [50, 235, 52, 6593, 6482, 38, 170]
LO, HI = F(326, 729), F(1, 2)
m = len(v1)
full = (1 << m) - 1

assert len({ic.val(v1, X) for X in range(1 << m)}) == 1 << m, "v1 not generic"
assert len({ic.val(v2, X) for X in range(1 << m)}) == 1 << m, "v2 not generic"
po = ic.pareto(v1, v2)
print("goods", m, " Pareto optimal splits", len(po))


def float_range(fam1, fam2, S):
    """min and max of r over weak CE (p, r), by float LP; variables p (m), r."""
    A = [ic.ind(S, m) + [-1], ic.ind(full ^ S, m) + [0]]
    b = [0.0, 1.0]
    for X in fam1:
        A.append([-t for t in ic.ind(X, m)] + [1]); b.append(0.0)
    for Y in fam2:
        A.append([-t for t in ic.ind(Y, m)] + [0]); b.append(-1.0)
    out = []
    for sgn in (1, -1):
        res = linprog([0] * m + [sgn], A_ub=A, b_ub=b, bounds=[(0, None)] * m + [(0, 1e6)], method="highs")
        if res.status != 0:
            return None
        out.append(res.x[-1])
    return out


certified = []
for S in po:
    fam1, fam2 = ic.families(v1, v2, S)
    rng = float_range(fam1, fam2, S)
    if rng is None:
        continue
    L, H = rng
    if H < float(LO) - 0.05 or L > float(HI) + 0.05:
        continue
    done = False
    for D in (10, 20, 50, 100, 1000):
        Lr, Hr = F(L).limit_denominator(D), F(H).limit_denominator(D)
        if Lr >= Hr:
            continue
        pL = ic.find_ce(fam1, fam2, S, m, Lr, strict=False)
        pH = ic.find_ce(fam1, fam2, S, m, Hr, strict=False)
        pM = ic.find_ce(fam1, fam2, S, m, (Lr + Hr) / 2, strict=True)
        if pL is not None and pH is not None and pM is not None:
            certified.append((Lr, Hr, S))
            print("  split", [g for g in range(m) if S >> g & 1], " float range (%.6f, %.6f)" % (L, H),
                  " certified open interval (%s, %s)" % (Lr, Hr))
            print("     weak prices at", Lr, ":", [str(t) for t in pL])
            print("     weak prices at", Hr, ":", [str(t) for t in pH])
            print("     strict prices at", (Lr + Hr) / 2, ":", [str(t) for t in pM])
            done = True
            break
    if not done:
        print("  split", [g for g in range(m) if S >> g & 1], " float range (%.6f, %.6f)" % (L, H), " NOT certified")

# cover the closed window [LO, HI] by the certified open intervals and single points
cur = LO
points = []
ok = True
while cur <= HI:
    best = None
    for Lr, Hr, S in certified:
        if Lr < cur < Hr and (best is None or Hr > best):
            best = Hr
    if best is None:
        # cur is not inside any certified open interval: check it as a single point
        hit = None
        for S in po:
            fam1, fam2 = ic.families(v1, v2, S)
            p = ic.find_ce(fam1, fam2, S, m, cur, strict=True)
            if p is not None:
                hit = (S, p)
                break
        if hit is None:
            print("  POINT WITHOUT A CE:", cur)
            ok = False
            break
        points.append(cur)
        print("  single point", cur, " strict CE with split", [g for g in range(m) if hit[0] >> g & 1],
              " prices", [str(t) for t in hit[1]])
        nxt = [Hr for Lr, Hr, S in certified if Lr <= cur < Hr]
        if not nxt:
            print("  no certified interval starts at", cur)
            ok = False
            break
        best = max(nxt)
    if best >= HI:
        # HI itself
        if not any(Lr < HI < Hr for Lr, Hr, S in certified):
            hit = None
            for S in po:
                fam1, fam2 = ic.families(v1, v2, S)
                p = ic.find_ce(fam1, fam2, S, m, HI, strict=True)
                if p is not None:
                    hit = (S, p)
                    break
            print("  end point", HI, " strict CE:", hit is not None)
            ok = ok and hit is not None
        break
    cur = best
print("window [%s, %s] covered exactly: %s" % (LO, HI, ok))
