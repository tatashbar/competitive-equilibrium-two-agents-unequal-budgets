"""Leftover slice: case II favourite-good pairs not settled by explicit bounds. Print values, S, R, optimal r (A) and q (B),
and the binding sets."""
import numpy as np, sys, itertools
from scipy.optimize import linprog
from po import setup, pareto
m, N, seed, show = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); rng = np.random.default_rng(seed); k_ = 0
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
        if min((1 - ap) / a, 1 + (1 - sp - s) / sp) <= max((1 - ap) / ap, (1 - sp) / sp) + 1e-12: continue
        Tp = [j for j in range(m) if j != e]; n = len(Tp)
        subs = [list(Z) for r in range(1, n + 1) for Z in itertools.combinations(Tp, r)]
        ind = lambda Z: np.array([1.0 if j in Z else 0.0 for j in Tp]); Sv = np.array([S[j] for j in Tp])
        W = [Z for Z in subs if v2[Z].sum() < s]; X = [Z for Z in subs if v1[Z].sum() > a]
        Zs = [Z for Z in subs if v2[Z].sum() < sp]; Ys = [Z for Z in subs if v1[Z].sum() > ap]
        ra = linprog(np.ones(n), A_ub=[ind(z) for z in W] + [-ind(z) for z in X], b_ub=[1] * len(W) + [-1] * len(X), A_eq=[Sv], b_eq=[1], bounds=[(0, None)] * n, method='highs')
        rb = linprog(-np.ones(n), A_ub=[ind(z) for z in Zs] + [-ind(z) for z in Ys], b_ub=[1] * len(Zs) + [-1] * len(Ys), bounds=[(0, None)] * n, method='highs')
        r, q = ra.x, rb.x
        bindX = [z for z in X if abs(ind(z) @ r - 1) < 1e-7 and not any(set(z2) < set(z) for z2 in X if abs(ind(z2) @ r - 1) < 1e-7)]
        bindZ = [z for z in Zs if abs(ind(z) @ q - 1) < 1e-7 and not any(set(z) < set(z2) for z2 in Zs if abs(ind(z2) @ q - 1) < 1e-7)]
        print(f"v1={dict(zip(range(m), v1.round(3)))}\n v2={dict(zip(range(m), v2.round(3)))} e={e} S={[j for j in Tp if S[j]]} a={a:.3f} s={s:.3f} a'={ap:.3f} s'={sp:.3f}")
        print(f" Rmin={ra.fun:.3f} r={dict(zip(Tp, r.round(3)))} binding X(min)={bindX}\n QB={-rb.fun:.3f} q={dict(zip(Tp, q.round(3)))} binding Z(max)={bindZ}")
        k_ += 1
        if k_ >= show: sys.exit()
