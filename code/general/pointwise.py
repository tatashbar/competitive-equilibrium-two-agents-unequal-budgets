"""Round 33: pointwise claim. Work in M' = M - x with C = (S, T'). P0 = {y >= 0: y(S)=1, y(Z) <= 1 when v2(Z) < s,
y(X) >= 1 when v1(X) > a}. W1 = {X: a - w1 < v1(X) < a}, W2 = {Z: s < v2(Z) < s + w2}. Claim: no y in P0 has
y(X) < 1 for some X in W1 and y(Z) > 1 for some Z in W2. Test every pair by LP (max t: y(X) <= 1 - t, y(Z) >= 1 + t)."""
import numpy as np, sys, collections, itertools
from scipy.optimize import linprog
from po import setup, pareto
m, Nit, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); c = collections.Counter(); shown = 0
for it in range(Nit):
    if it % 2: base = rng.choice([1, 1, .3, .05], m); v1 = base * (1 + .1 * rng.standard_normal(m)) ** 2; v2 = rng.permutation(base) * (1 + .1 * rng.standard_normal(m)) ** 2
    else: v1 = rng.random(m) ** rng.choice([1, 2, 3, 4]); v2 = rng.random(m) ** rng.choice([1, 2, 3, 4])
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2)
    for i in range(len(P) - 1):
        k, k2 = P[i], P[i + 1]; S, Sp = B[k], B[k2]
        if S.sum() == 0 or Sp.sum() == m or (S * (1 - Sp)).sum() > 0: continue
        x = int(np.nonzero(Sp - S)[0][0]); keep = np.array([j for j in range(m) if j != x])
        Bm = B[B[:, x] == 0][:, keep]; Sm = S[keep]; p1 = v1[keep]; p2 = v2[keep]; w1, w2 = v1[x], v2[x]
        a, s = Sm @ p1, Sm @ p2; b1 = Bm @ p1; b2 = Bm @ p2; n = m - 1
        D0 = Bm[(b2 < s - 1e-12) & (Bm.sum(1) > 0)]; U0 = Bm[b1 > a + 1e-12]
        W1 = Bm[(b1 > a - w1 + 1e-12) & (b1 < a - 1e-12)]; W2 = Bm[(b2 > s + 1e-12) & (b2 < s + w2 - 1e-12)]
        c['moves'] += 1; c['W1 nonempty'] += len(W1) > 0; c['W2 nonempty'] += len(W2) > 0
        bad = False
        for X in W1:
            for Z in W2:
                if (X == Z).all(): continue
                A_ub = np.r_[D0, -U0, [X], [-Z]]; A_ub = np.c_[A_ub, np.r_[np.zeros(len(D0) + len(U0)), 1, 1]]
                b_ub = np.r_[np.ones(len(D0)), -np.ones(len(U0)), 1, -1]
                r = linprog(np.r_[np.zeros(n), -1], A_ub=A_ub, b_ub=b_ub, A_eq=[np.r_[Sm, 0]], b_eq=[1], bounds=[(0, None)] * n + [(None, 1)], method='highs')
                if r.status == 0 and -r.fun > 1e-9: bad = True; break
            if bad: break
        c['pointwise fails'] += bad
        if bad and shown < 3:
            shown += 1; print('  fail: X', np.nonzero(X)[0].tolist(), 'Z', np.nonzero(Z)[0].tolist(), 'S', np.nonzero(Sm)[0].tolist(), 'v1', np.round(p1, 3).tolist(), 'v2', np.round(p2, 3).tolist(), 'w', round(w1, 3), round(w2, 3))
print('m', m, dict(c))
