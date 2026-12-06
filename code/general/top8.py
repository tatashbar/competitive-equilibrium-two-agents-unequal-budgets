"""Top case: for the optimal B price q (max total, then max q(S)), how much must r differ? Test rule T1: r = q on R and
r = q + (1 - q(S)) * (unit mass on one good of S) - with total kept by shaving R; report whether r = q/q(S) on S, q on R
minus shave works, and print small examples of the minimal-transfer pair."""
import numpy as np, sys, collections, itertools
from scipy.optimize import linprog
from po import setup, pareto
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); c = collections.Counter(); shown = 0
for it in range(N):
    v1 = rng.random(m) ** rng.choice([1, 2, 3, 4]); v2 = rng.random(m) ** rng.choice([1, 2, 3, 4])
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2)
    for i in range(len(P) - 1):
        k, k2 = P[i], P[i + 1]; S, Sp = B[k], B[k2]
        if not (Sp.sum() == 1 and (S * Sp).sum() == 0): continue
        a, s, ap, sp = u1[k], u2[k], u1[k2], u2[k2]; e = int(np.argmax(Sp))
        if any(v2[j] >= sp for j in range(m) if j != e) or S.sum() == m - 1: continue
        Tp = [j for j in range(m) if j != e]; n = len(Tp)
        subs = [list(Z) for r in range(1, n + 1) for Z in itertools.combinations(Tp, r)]
        ind = lambda Z: np.array([1.0 if j in Z else 0.0 for j in Tp]); Sv = np.array([S[j] for j in Tp])
        W = [Z for Z in subs if v2[Z].sum() < s]; X = [Z for Z in subs if v1[Z].sum() > a]
        Zs = [Z for Z in subs if v2[Z].sum() < sp]; Ys = [Z for Z in subs if v1[Z].sum() > ap]
        # PB: rows on q
        Aq = [ind(z) for z in Zs] + [-ind(z) for z in Ys]; bq = [1] * len(Zs) + [-1] * len(Ys)
        QB = -linprog(-np.ones(n), A_ub=Aq, b_ub=bq, bounds=[(0, None)] * n, method='highs').fun
        rq = linprog(-Sv, A_ub=Aq + [-np.ones(n)], b_ub=bq + [-QB + 1e-9], bounds=[(0, None)] * n, method='highs'); q = rq.x; lam = Sv @ q
        # rule: r = q on S scaled to 1, and on R: q * kappa, kappa = (QB-1)/q(R)
        qR = (1 - Sv) @ q; kap = (QB - 1) / qR if qR > 1e-12 else 0
        r = np.where(Sv > 0, q / lam if lam > 1e-12 else 0, q * kap)
        okW = all(ind(z) @ r <= 1 + 1e-9 for z in W); okX = all(ind(z) @ r >= 1 - 1e-9 for z in X)
        c['top R nonempty'] += 1; c['q(S)=1 at some optimum'] += lam > 1 - 1e-7; c['scale rule ok'] += okW and okX
        c['scale rule W ok'] += okW; c['scale rule X ok'] += okX
        if not (okW and okX) and shown < 3:
            shown += 1; print(dict(v1=v1.round(3).tolist(), v2=v2.round(3).tolist(), e=e, S=[j for j in Tp if S[j]], q=dict(zip(Tp, q.round(3))), r=dict(zip(Tp, r.round(3))), QB=round(QB, 3)))
print('m', m, dict(c))
