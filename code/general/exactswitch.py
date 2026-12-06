"""Exact check of the switching lemma: for every pair of consecutive frontier splits A = (S, T), B = (S', T'),
find p >= 0 and r >= 0 with A and B both satisfying the weak equilibrium conditions at budgets (r, 1), and verify in exact
integer arithmetic. Integer-valued generic markets (all bundle values distinct for each agent)."""
import numpy as np, itertools, sys, time, math
from fractions import Fraction as F
from scipy.optimize import linprog
from exactcover import gen
def lcm(a, b): return a * b // math.gcd(a, b)
def run(m, N, seed, top):
    rng = np.random.default_rng(seed); st = dict(markets=0, pairs=0, exact_ok=0, lp_infeasible=0, rational_fail=0); t0 = time.time()
    for n in range(N):
        v1, v2, Bm, s1, s2 = gen(m, rng, top); nb = len(Bm); st['markets'] += 1
        order = sorted(range(nb), key=lambda k: -s1[k]); best = -1; po = []
        for k in order:
            if s2[nb-1-k] > best: po.append(k); best = s2[nb-1-k]
        po.sort(key=lambda k: s1[k])
        Bf = Bm.astype(float)
        for ka, kb in zip(po, po[1:]):
            st['pairs'] += 1
            I1 = np.where(s1 > s1[ka])[0]; I2 = np.where(s2 > s2[nb-1-kb])[0]
            rows = []; rhs = []
            for k in (ka, kb):                      # budgets: p(S) <= r, p(T) <= 1
                rows.append(np.r_[Bf[k], -1]); rhs.append(0); rows.append(np.r_[1 - Bf[k], 0]); rhs.append(1)
            for U in I1: rows.append(np.r_[-Bf[U], 1]); rhs.append(0)      # p(U) >= r
            for W in I2: rows.append(np.r_[-Bf[W], 0]); rhs.append(-1)     # p(W) >= 1
            rs = linprog(np.r_[np.ones(m), 0], A_ub=np.array(rows), b_ub=np.array(rhs, float), bounds=[(0, None)] * (m + 1), method='highs')
            if rs.status: st['lp_infeasible'] += 1; print('LP INFEASIBLE', v1, v2, ka, kb); continue
            ok = False
            for D in (100, 10**4, 10**6, 10**9):
                q = [F(float(x)).limit_denominator(D) for x in rs.x]
                if min(q) < 0: continue
                L = 1
                for x in q: L = lcm(L, x.denominator)
                P = np.array([int(x * L) for x in q[:m]], dtype=object); R = int(q[m] * L); one = L
                pb = Bm.astype(object) @ P
                good = all(pb[k] <= R and pb[nb-1-k] <= one for k in (ka, kb)) and all(pb[U] >= R for U in I1) and all(pb[W] >= one for W in I2)
                if good: ok = True; break
            if ok: st['exact_ok'] += 1
            else: st['rational_fail'] += 1; print('RATIONAL FAIL', v1, v2, ka, kb)
    print(f'm={m}: {st}, {time.time()-t0:.0f}s', flush=True)
if __name__ == '__main__':
    run(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
