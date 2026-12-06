"""Exact existence check, market by market, for any number of goods (integer values, exact fractions).
Every r = b1/b2 other than 1 must be covered by:
  proven closed-form intervals (Lemma A combination prices, Lemma B one-agent prices, all-to-one intervals), plus
  LP intervals of the two frontier splits next to each Theorem-D window, certified exactly
  (weak prices at both rational endpoints or a recession ray, strict prices at an interior point; convexity covers the rest).
Points left uncovered (finitely many endpoints) are checked one by one with exact strict prices."""
import numpy as np, itertools, random, sys, time
from fractions import Fraction as F
from scipy.optimize import linprog
from po import lp_interval
def gen(m, rng, top):
    while True:
        sd = rng.choice([0.6, 1.2, 2.0])
        v1 = [max(1, int(round(np.exp(rng.normal(0, sd)) * top))) for _ in range(m)]
        v2 = [max(1, int(round(np.exp(rng.normal(0, sd)) * top))) for _ in range(m)]
        Bm = np.array(list(itertools.product([0, 1], repeat=m)), dtype=np.int64)
        s1 = Bm @ np.array(v1); s2 = Bm @ np.array(v2)
        if len(set(s1)) == 2**m and len(set(s2)) == 2**m: return v1, v2, Bm, s1, s2
def rat(x, D): return F(float(x)).limit_denominator(D)
class Market:
    def __init__(s, m, v1, v2, Bm, s1, s2):
        s.m, s.Bm = m, Bm; s.n1, s.n2 = int(s1[-1]), int(s2[-1]); s.s1, s.s2 = s1, s2; nb = len(Bm); s.nb = nb
        s.c_of = s2[::-1]                                    # v2 of complement of bundle k (index nb-1-k is the complement)
    def a(s, k): return F(int(s.s1[k]), s.n1)
    def c(s, k): return F(int(s.s2[s.nb - 1 - k]), s.n2)
    def po(s):
        order = sorted(range(s.nb), key=lambda k: -s.s1[k]); best = -1; out = []
        for k in order:
            if s.s2[s.nb-1-k] > best: out.append(k); best = s.s2[s.nb-1-k]
        return sorted(out, key=lambda k: s.s1[k])
    def improv(s, k):
        comp = s.nb - 1 - k
        return np.where(s.s1 > s.s1[k])[0], np.where(s.s2 > s.s2[comp])[0]
    def check(s, k, r, p, strict):
        if min(p) < 0: return False
        P = lambda T: sum(p[i] for i in range(s.m) if s.Bm[T][i])
        if P(k) > r or P(s.nb - 1 - k) > 1: return False
        b1, b2 = s.improv(k)
        if strict: return all(P(T) > r for T in b1) and all(P(T) > 1 for T in b2)
        return all(P(T) >= r for T in b1) and all(P(T) >= 1 for T in b2)
    def solve(s, k, r, strict):
        b1, b2 = s.improv(k); m = s.m; Sv = s.Bm[k]; Sc = 1 - Sv
        A = [np.r_[Sv, 0], np.r_[Sc, 0]] + [np.r_[-s.Bm[T], 1] for T in b1] + [np.r_[-s.Bm[T], 1] for T in b2]
        b = [float(r), 1.0] + [-float(r)] * len(b1) + [-1.0] * len(b2)
        c = np.zeros(m + 1); c[m] = -1 if strict else 0
        rs = linprog(c, A_ub=np.array(A, float), b_ub=np.array(b), bounds=[(0, None)] * m + ([(None, 1)] if strict else [(0, 0)]), method='highs')
        if rs.status: return None
        for D in (10**4, 10**6, 10**9):
            p = [rat(x, D) for x in rs.x[:m]]
            if s.check(k, r, p, strict): return p
        return None
    def ray(s, k):
        b1, b2 = s.improv(k); m = s.m; Sv = s.Bm[k]; Sc = 1 - Sv
        A = [Sv, Sc] + [-s.Bm[T] for T in b1] + [-s.Bm[T] for T in b2]; b = [1, 0] + [-1] * len(b1) + [0] * len(b2)
        rs = linprog(np.ones(m), A_ub=np.array(A, float), b_ub=np.array(b, float), bounds=[(0, None)] * m, method='highs')
        if rs.status: return False
        d = [rat(x, 10**6) for x in rs.x]; Pd = lambda T: sum(d[i] for i in range(m) if s.Bm[T][i])
        return min(d) >= 0 and Pd(k) <= 1 and Pd(s.nb-1-k) <= 0 and all(Pd(T) >= 1 for T in b1) and all(Pd(T) >= 0 for T in b2)
def nextabove(vals, x):
    bigger = [v for v in vals if v > x]; return min(bigger) if bigger else None
def run(m, N, seed, top):
    rng = np.random.default_rng(seed); stats = dict(markets=0, windows=0, window_one_split=0, points_checked=0, failures=0); t0 = time.time()
    INF = None
    for n in range(N):
        v1, v2, Bm, s1, s2 = gen(m, rng, top); M = Market(m, v1, v2, Bm, s1, s2); po = M.po(); stats['markets'] += 1
        vals1 = sorted(set(F(int(x), M.n1) for x in s1)); vals2 = sorted(set(F(int(x), M.n2) for x in s2))
        ivs = [(F(m), INF), (F(0), F(1, m))]           # all-to-agent-1 for r > m, all-to-agent-2 for r < 1/m (open)
        for k in po:
            a, c = M.a(k), M.c(k)
            if 0 < a < 1 and 0 < c < 1:
                lo, hi = sorted([a / (1 - a), (1 - c) / c]); ivs.append((lo, hi))          # Lemma A (open interval inside)
            if 0 < a < 1:
                ap = nextabove(vals1, a); ivs.append((a / (1 - a), ap / (1 - a)))         # Lemma B, agent 1 prices
            if 0 < c < 1:
                cp = nextabove(vals2, c); ivs.append(((1 - c) / cp, (1 - c) / c))         # Lemma B, agent 2 prices
        def gaps(ivs):
            srt = sorted(ivs, key=lambda x: x[0]); cur = F(0); g = []
            for lo, hi in srt:
                if lo > cur: g.append((cur, lo))
                if hi is INF: return g
                cur = max(cur, hi)
            g.append((cur, INF)); return g
        # windows: open gaps of positive length
        u1 = s1 / M.n1; u2 = s2 / M.n2; Bf = Bm.astype(float)
        for lo, hi in [g for g in gaps(ivs) if g[1] is INF or g[1] > g[0]]:
            stats['windows'] += 1; single = False
            for k in po:                                   # certify every frontier split whose LP interval meets the window
                I = lp_interval(Bf, u1, u2, k)
                if I is None: continue
                L = rat(I[0], 1000); bounded = I[1] < 1e5; H = rat(I[1], 1000) if bounded else INF
                if (H is not INF and H <= lo) or (hi is not INF and L >= hi): continue
                ok = M.solve(k, L, False) is not None
                if ok and bounded: ok = M.solve(k, H, False) is not None and M.solve(k, (L + H) / 2, True) is not None
                if ok and not bounded: ok = M.ray(k) and M.solve(k, L + 1, True) is not None
                if not ok: stats['cert_fail'] = stats.get('cert_fail', 0) + 1; continue
                ivs.append((L, H))
                if L <= lo and (H is INF or (hi is not INF and H >= hi)): single = True
            stats['window_one_split'] += single
            if not single and len(stats.setdefault('multi', [])) < 3: stats['multi'].append((str(lo), str(hi), v1, v2))
        # remaining uncovered points (endpoints): check each r != 1 exactly
        pts = set()
        for lo, hi in gaps(ivs):
            if hi is not INF and hi > lo: stats['failures'] += 1; print('UNCOVERED INTERVAL', lo, hi, v1, v2); continue
            pts.add(lo)
        allend = set(x for iv in ivs for x in iv if x is not INF)
        covered_open = lambda r: any(lo < r and (hi is INF or r < hi) for lo, hi in ivs)
        for r in sorted(allend):
            if r == 1 or r == 0 or covered_open(r): continue
            stats['points_checked'] += 1
            if not any(M.solve(k, r, True) is not None for k in po):
                stats['failures'] += 1; print('POINT FAIL', r, v1, v2)
    print(f'm={m}: {stats}, {time.time()-t0:.0f}s')
if __name__ == '__main__':
    run(int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 100)
