"""Case II favourite-good pairs: Rmin vs simple targets. core = some good of S lies in every X in T' with v1(X)>a (then Rmin=1).
Test: Rmin <= max((1-s')/s', (1-a')/a')  (A clears at min(s', a'))."""
import numpy as np, sys, itertools, collections
from scipy.optimize import linprog
from po import setup, pareto
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); c = collections.Counter(); ex = []
for it in range(N):
    v1 = rng.random(m) ** rng.choice([1, 2, 3, 4]); v2 = rng.random(m) ** rng.choice([1, 2, 3, 4])
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2)
    for i in range(len(P) - 1):
        k, k2 = P[i], P[i + 1]; S, Sp = B[k], B[k2]
        if not (Sp.sum() == 1 and (S * Sp).sum() == 0): continue
        a, s, ap, sp = u1[k], u2[k], u1[k2], u2[k2]; e = int(np.argmax(Sp))
        if any(v2[j] >= sp for j in range(m) if j != e) or sp > .5: continue
        Tp = [j for j in range(m) if j != e]; n = len(Tp)
        subs = [list(Z) for r in range(1, n + 1) for Z in itertools.combinations(Tp, r)]
        ind = lambda Z: np.array([1.0 if j in Z else 0.0 for j in Tp]); Sv = np.array([S[j] for j in Tp])
        W = [Z for Z in subs if v2[Z].sum() < s]; X = [Z for Z in subs if v1[Z].sum() > a]
        Zs = [Z for Z in subs if v2[Z].sum() < sp]; Ys = [Z for Z in subs if v1[Z].sum() > ap]
        Rmin = linprog(np.ones(n), A_ub=[ind(z) for z in W] + [-ind(z) for z in X], b_ub=[1] * len(W) + [-1] * len(X), A_eq=[Sv], b_eq=[1], bounds=[(0, None)] * n, method='highs').fun
        QB = -linprog(-np.ones(n), A_ub=[ind(z) for z in Zs] + [-ind(z) for z in Ys], b_ub=[1] * len(Zs) + [-1] * len(Ys), bounds=[(0, None)] * n, method='highs').fun
        settled = min((1 - ap) / a, 1 + (1 - sp - s) / sp) <= max((1 - ap) / ap, (1 - sp) / sp) + 1e-12
        core = set(j for j in Tp if S[j]); [core.intersection_update(z) for z in X]
        key = 'settled' if settled else 'left'; c[key] += 1
        c[key + ' core'] += bool(core); c[key + ' Rmin=1'] += Rmin < 1 + 1e-9
        c[key + ' Rmin<=max'] += Rmin <= max((1 - sp) / sp, (1 - ap) / ap) + 1e-9
        c[key + ' Rmin<=QB'] += Rmin <= QB + 1e-9
        if not settled and Rmin > 1 + 1e-9 and len(ex) < 3: ex.append((dict(zip(range(m), v1.round(3))), dict(zip(range(m), v2.round(3))), e, sorted(int(j) for j in Tp if S[j]), round(Rmin, 3), round(QB, 3), round(a, 3), round(s, 3), round(ap, 3), round(sp, 3)))
print('m', m, dict(c)); [print(x) for x in ex]
