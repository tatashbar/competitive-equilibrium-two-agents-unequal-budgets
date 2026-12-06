"""Exact rational certificates that each computed budget interval is really covered:
weak CE prices at both endpoints (or a recession ray when unbounded) and strictly feasible prices inside.
By convexity this proves every r strictly inside the interval admits a CE with that allocation."""
import numpy as np, pickle, sys, time
from fractions import Fraction as Fr
from scipy.optimize import linprog
m = int(sys.argv[1]); B, sup, lab = pickle.load(open(f'up{m}.pkl', 'rb')); nb = len(B)
(res,) = pickle.load(open(f'tables{m}.pkl', 'rb'))
def bits(mask): return [k for k in range(nb) if (mask >> k) & 1]
def rat(x, D=10000): return Fr(float(x)).limit_denominator(D)
def solve_fixed_r(S, b1, b2, r, maxeps):
    Sv = B[S]; Sc = 1 - Sv; A = []; b = []; nv = m + 1
    def row(pv, e): x = np.zeros(nv); x[:m] = pv; x[m] = e; return x
    A.append(row(Sv, 0)); b.append(r); A.append(row(Sc, 0)); b.append(1)
    for T in b1: A.append(row(-B[T], 1)); b.append(-r)
    for T in b2: A.append(row(-B[T], 1)); b.append(-1)
    c = np.zeros(nv); c[m] = -1 if maxeps else 0
    rs = linprog(c, A_ub=np.array(A), b_ub=np.array(b, float), bounds=[(0, None)]*m + ([(None, 1)] if maxeps else [(0, 0)]), method='highs')
    return rs.x[:m] if rs.status == 0 else None
def check(S, b1, b2, r, p, strict):
    P = lambda T: sum(p[i] for i in range(m) if B[T][i])
    Sv = [i for i in range(m) if B[S][i]]
    if any(x < 0 for x in p): return False
    if sum(p[i] for i in Sv) > r or sum(p[i] for i in range(m) if i not in Sv) > 1: return False
    if strict: return all(P(T) > r for T in b1) and all(P(T) > 1 for T in b2)
    return all(P(T) >= r for T in b1) and all(P(T) >= 1 for T in b2)
def ray(S, b1, b2):
    # d >= 0 with d(S) <= 1, d(Sc) <= 0, d(T) >= 1 for T in b1, d(T) >= 0 for T in b2 (r grows at unit rate)
    Sv = B[S]; Sc = 1 - Sv; A = [Sv, Sc] + [-B[T] for T in b1] + [-B[T] for T in b2]
    b = [1, 0] + [-1]*len(b1) + [0]*len(b2)
    rs = linprog(np.ones(m), A_ub=np.array(A, float), b_ub=np.array(b, float), bounds=[(0, None)]*m, method='highs')
    if rs.status: return False
    d = [rat(x) for x in rs.x]; Pd = lambda T: sum(d[i] for i in range(m) if B[T][i])
    return (min(d) >= 0 and Pd(S) <= 1 and sum(d[i] for i in range(m) if not B[S][i]) <= 0
            and all(Pd(T) >= 1 for T in b1) and all(Pd(T) >= 0 for T in b2))
t0 = time.time(); ok = fail = 0; E = set(); fails = []
for k, u1s, u2s, tab in res:
    for i, U1 in enumerate(u1s):
        for j, U2 in enumerate(u2s):
            lo, hi = tab[i, j]
            if not np.isfinite(lo): continue
            b1, b2 = bits(U1), bits(U2)
            L = rat(lo, 100); good = abs(float(L) - lo) < 1e-7; E.add(L)
            pts = [(L, False)]
            if hi < 1e5:
                Hh = rat(hi, 100); good &= abs(float(Hh) - hi) < 1e-7; E.add(Hh); pts += [(Hh, False), ((L + Hh) / 2, True)]
            else:
                good &= ray(k, b1, b2); pts += [(L + 1, True)]
            for r, strict in pts:
                if not good: break
                x = solve_fixed_r(k, b1, b2, float(r), strict)
                good = x is not None and check(k, b1, b2, r, [rat(v) for v in x], strict)
            if good: ok += 1
            else: fail += 1; fails.append((k, U1, U2, lo, hi))
print(f'm={m}: certified {ok} intervals exactly, {fail} failed, {time.time()-t0:.0f}s')
print('endpoint set', sorted(E))
pickle.dump(fails, open(f'certfail{m}.pkl', 'wb'))
