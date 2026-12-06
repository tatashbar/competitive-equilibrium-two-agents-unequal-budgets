"""Multi-good neighbours (not S'={e} disjoint). v1-perturbation families.
A: p = (b/a)(v1 - d), d >= 0, d <= v1, d(S) = 0, d(X) <= v1(X) - a for every X with v1(X) > a. Clears up to b = a/(1 - Dmax).
B: p = (b/a')(v1 + g), g >= 0, g(S') = 0, v1(W) + g(W) <= a' for every W with v2(W) < s'. Clears down to b = a'/(1 + Gmax).
(v2 versions by symmetry.) Does max(A bounds) >= min(B bounds) give overlap? Compare with true hi_A, lo_B."""
import numpy as np, sys, collections
from scipy.optimize import linprog
from po import setup, pareto, lp_interval
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); c = collections.Counter(); ex = []
sh = lambda r: r / (1 + r)
def famA(B, v, S, lev, u):            # max d(M): d<=v, d(S)=0, d(X) <= v(X)-lev for u(X) > lev
    m = len(v); X = B[u > lev + 1e-12]
    r = linprog(-np.ones(m), A_ub=X, b_ub=X @ v - lev, A_eq=[S], b_eq=[0], bounds=[(0, vi) for vi in v], method='highs')
    return -r.fun if r.status == 0 else 0.0
def famB(B, v, Sp, lev, uW, thr):     # max g(M): g(S')=0, v(W)+g(W) <= lev for uW(W) < thr
    m = len(v); W = B[(uW < thr - 1e-12) & (B.sum(1) > 0)]
    r = linprog(-np.ones(m), A_ub=W, b_ub=lev - W @ v, A_eq=[Sp], b_eq=[0], bounds=[(0, None)] * m, method='highs')
    return -r.fun if r.status == 0 else (np.inf if r.status == 3 else 0.0)
for it in range(N):
    v1 = rng.random(m) ** rng.choice([1, 2, 3, 4]); v2 = rng.random(m) ** rng.choice([1, 2, 3, 4])
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2)
    for i in range(len(P) - 1):
        k, k2 = P[i], P[i + 1]; S, Sp = B[k], B[k2]; a, s, ap, sp = u1[k], u2[k], u1[k2], u2[k2]
        if S.sum() == 0 or Sp.sum() == m: continue
        if Sp.sum() == 1 and (S * Sp).sum() == 0: continue
        if not (sp <= .5 and max(a, s) < min(ap, sp)): continue      # nontrivial case II
        T, Tp = 1 - S, 1 - Sp
        # A by v1: hiA >= a/(1-DA1). A by v2 (agent 2 side, mirror): agent 2 holds T with value c=1-s; p=( (1-b)/c )(v2 - d) ...
        DA1 = famA(B, v1, S, a, u1); bA1 = a / (1 - DA1) if DA1 < 1 else 1
        # mirror for agent 2 in A: agent 2's level c = 1-s on T, preferred X: u2 > c; d(T)=0; 1-b = c/(1-D) -> b = 1 - c/(1-D)
        DA2 = famA(B, v2, T, 1 - s, u2); bA2 = 1 - (1 - s) / (1 - DA2) if DA2 < 1 else 1
        # B by v1 raised: lo_B <= a'/(1+G)
        G1 = famB(B, v1, Sp, ap, u2, sp); bB1 = ap / (1 + G1)
        # B mirror: agent 2 holds T', level c'=1-s', raise v2 off T', constraint v2(W)+g(W) <= c' for W with v1(W) < 1 - a'?? (W = complements of agent 1's preferred: u1(M-W) > a' iff u1(W) < 1-a')
        G2 = famB(B, v2, Tp, 1 - sp, u1, 1 - ap); bB2 = 1 - (1 - sp) / (1 + G2)
        hiA = sh(lp_interval(B, u1, u2, k)[1]); loB = sh(lp_interval(B, u1, u2, k2)[0])
        lo = min(bB1, bB2); hi = max(bA1, bA2)
        c['pairs'] += 1; c['families overlap'] += hi >= lo - 1e-9; c['true overlap'] += hiA >= loB - 1e-9
        c['A fam exact'] += abs(hi - hiA) < 1e-7; c['B fam exact'] += abs(lo - loB) < 1e-7
        if hi < lo - 1e-9 and len(ex) < 3: ex.append(dict(S=S.astype(int).tolist(), Sp=Sp.astype(int).tolist(), a=round(a, 4), s=round(s, 4), ap=round(ap, 4), sp=round(sp, 4), bA1=round(bA1, 4), bA2=round(bA2, 4), bB1=round(bB1, 4), bB2=round(bB2, 4), hiA=round(hiA, 4), loB=round(loB, 4)))
print('m', m, dict(c)); [print(x) for x in ex]
