"""Top case: is there a pair r in PA, q in PB with r(T') <= q(T') and r <= q on R, r >= q on S (mass moved from R to S)?"""
import numpy as np, sys, collections, itertools
from scipy.optimize import linprog
from po import setup, pareto
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); c = collections.Counter()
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
        ind = lambda Z: np.array([1.0 if j in Z else 0.0 for j in Tp]); Sv = np.array([S[j] for j in Tp]); Rv = 1 - Sv
        W = [Z for Z in subs if v2[Z].sum() < s]; X = [Z for Z in subs if v1[Z].sum() > a]
        Zs = [Z for Z in subs if v2[Z].sum() < sp]; Ys = [Z for Z in subs if v1[Z].sum() > ap]
        o = np.zeros(n); rows = []; rhs = []
        for z in W: rows.append(np.r_[ind(z), o]); rhs.append(1)
        for z in X: rows.append(np.r_[-ind(z), o]); rhs.append(-1)
        for z in Zs: rows.append(np.r_[o, ind(z)]); rhs.append(1)
        for z in Ys: rows.append(np.r_[o, -ind(z)]); rhs.append(-1)
        rows.append(np.r_[np.ones(n), -np.ones(n)]); rhs.append(0)
        base = (rows, rhs); eq = [np.r_[Sv, o]]
        def feas(extra):
            R_, b_ = list(rows), list(rhs)
            for g in range(n):
                if 'R' in extra and Rv[g]: e_ = np.zeros(2 * n); e_[g] = 1; e_[n + g] = -1; R_.append(e_); b_.append(0)
                if 'S' in extra and Sv[g]: e_ = np.zeros(2 * n); e_[g] = -1; e_[n + g] = 1; R_.append(e_); b_.append(0)
            return linprog(np.zeros(2 * n), A_ub=R_, b_ub=b_, A_eq=eq, b_eq=[1], bounds=[(0, None)] * (2 * n), method='highs').status == 0
        c['top'] += 1; c['plain'] += feas(''); c['r<=q on R'] += feas('R'); c['and r>=q on S'] += feas('RS')
print('m', m, dict(c))
