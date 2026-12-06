"""Top case via the reduced LPs. A clears at b iff b <= 1/(1+Rmin), Rmin = min r(T') s.t. r(S)=1, r(W)<=1 for v2(W)<s,
r(X)>=1 for X in T' with v1(X)>a. B clears at b iff b >= 1/(1+QB), QB = max q(T') s.t. q(Z)<=1 for v2(Z)<s', q(Y)>=1 for
v1(Y)>a'. Check these match lp_interval, and record Rmin, QB and candidate bounds."""
import numpy as np, sys, collections, itertools
from scipy.optimize import linprog
from po import setup, pareto, lp_interval
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
sh = lambda r: r / (1 + r); c = collections.Counter(); rows = []
for it in range(N):
    v1 = rng.random(m) ** rng.choice([1, 2, 3, 4]); v2 = rng.random(m) ** rng.choice([1, 2, 3, 4])
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2)
    for i in range(len(P) - 1):
        k, k2 = P[i], P[i + 1]; S, Sp = B[k], B[k2]
        if not (Sp.sum() == 1 and (S * Sp).sum() == 0): continue
        a, s, ap, sp = u1[k], u2[k], u1[k2], u2[k2]; e = int(np.argmax(Sp))
        if any(v2[j] >= sp for j in range(m) if j != e): continue
        Tp = [j for j in range(m) if j != e]; n = len(Tp)
        subs = [list(Z) for r in range(1, n + 1) for Z in itertools.combinations(Tp, r)]
        ind = lambda Z: [1.0 if j in Z else 0.0 for j in Tp]
        Sv = [S[j] for j in Tp]
        W = [ind(Z) for Z in subs if v2[Z].sum() < s]; X = [ind(Z) for Z in subs if v1[Z].sum() > a]
        Zs = [ind(Z) for Z in subs if v2[Z].sum() < sp]; Ys = [ind(Z) for Z in subs if v1[Z].sum() > ap]
        ra = linprog(np.ones(n), A_ub=(W + [[-x for x in r] for r in X]) or None, b_ub=([1] * len(W) + [-1] * len(X)) or None,
                     A_eq=[Sv], b_eq=[1], bounds=[(0, None)] * n, method='highs')
        rb = linprog(-np.ones(n), A_ub=Zs + [[-x for x in r] for r in Ys], b_ub=[1] * len(Zs) + [-1] * len(Ys), bounds=[(0, None)] * n, method='highs')
        Rmin, QB = ra.fun, -rb.fun; iv = lp_interval(B, u1, u2, k); iv2 = lp_interval(B, u1, u2, k2)
        c['top'] += 1; c['match A'] += abs(min(sh(iv[1]), .5) - 1 / (1 + Rmin)) < 1e-6; c['match B'] += abs(sh(iv2[0]) - 1 / (1 + QB)) < 1e-6
        c['Rmin<=QB'] += Rmin <= QB + 1e-9
        R = 1 - sp - s
        c['QB>=1+v2(R)/sp'] += QB >= 1 + R / sp - 1e-9
        c['Rmin<=1+v2(R)/sp'] += Rmin <= 1 + R / sp + 1e-9
        rows.append((QB - Rmin, a, s, ap, sp, Rmin, QB))
print('m', m, dict(c)); rows.sort(); print([tuple(round(x, 4) for x in r) for r in rows[:5]])
