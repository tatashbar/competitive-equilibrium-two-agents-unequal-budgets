"""Collect neighbour pairs failing the disjunction (lo_B <= v1(S) or hi_A >= v2(S')) and print, at a point just past the
range end, the most balanced blocking certificate for each split (support, weights, capacities)."""
import numpy as np, sys, collections
from fractions import Fraction as Fr
from scipy.optimize import linprog
from po import setup, pareto, lp_interval
m, N, seed, maxshow = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); rng = np.random.default_rng(seed)
sh = lambda r: r / (1 + r); shown = 0
def cert(S, T, Fs, Gs, b, kind):
    nF, nG = len(Fs), len(Gs); n = nF + nG + 2; mm = len(S)
    A_ub = np.hstack([Fs.T, Gs.T, -S[:, None], -T[:, None]]); A_eq = np.r_[np.full(nF, b), np.full(nG, 1 - b), -b, -(1 - b)][None]
    c = np.r_[np.zeros(nF), -np.ones(nG), -1, 1] if kind == 'A' else np.r_[-np.ones(nF), np.zeros(nG), 1, -1]
    r = linprog(c, A_ub=A_ub, b_ub=np.zeros(mm), A_eq=A_eq, b_eq=[1], bounds=[(0, None)] * n, method='highs')
    return r
fmt = lambda U: ''.join('S' if s and u else ('T' if u else '.') for u, s in zip(U, SS))
for it in range(N):
    p = rng.choice([1, 2, 3]); v1 = rng.random(m) ** p; v2 = rng.random(m) ** p
    _, _, _, B, u1, u2 = setup(v1, v2); P = pareto(u1, u2); iv = [lp_interval(B, u1, u2, k) for k in P]; nb = len(B)
    for i in range(len(P) - 1):
        kA, kB = P[i], P[i + 1]; a, s2p = u1[kA], u2[kB]; hA, lB = sh(iv[i][1]), sh(iv[i + 1][0])
        if lB <= a + 1e-9 or hA >= s2p - 1e-9: continue
        print(f'--- pair: v1(S)={a:.4f} v2(S)={u2[kA]:.4f} v1(S\')={u1[kB]:.4f} v2(S\')={s2p:.4f}  hi_A={Fr(hA).limit_denominator(99)} lo_B={Fr(lB).limit_denominator(99)}')
        for kind, k, b in (('A', kA, hA + 1e-5), ('B', kB, lB - 1e-5)):
            S = B[k]; T = 1 - S; comp = nb - 1 - k; SS = B[kA]
            Fs = B[u1 > u1[k] + 1e-12]; Gs = B[u2 > u2[comp] + 1e-12]
            r = cert(S, T, Fs, Gs, b, kind); x = r.x; nF, nG = len(Fs), len(Gs)
            print(f'  {kind}: S={fmt(S)} sigma={x[-2]:.3f} tau={x[-1]:.3f} slack={r.fun:+.3f}  (letters mark goods in S/T of the LOWER split)')
            for j in np.where(x[:nF] > 1e-7)[0]: print(f'     agent1-preferred {fmt(Fs[j])} w={x[j]:.3f}')
            for j in np.where(x[nF:nF + nG] > 1e-7)[0]: print(f'     agent2-preferred {fmt(Gs[j])} w={x[nF + j]:.3f}')
        shown += 1
        if shown >= maxshow: sys.exit()
