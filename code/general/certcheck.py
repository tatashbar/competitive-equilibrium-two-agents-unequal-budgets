"""Lemma under test. Split A=(S,T) blocked just above hi_A: is there a Farkas certificate
   sum alpha 1_U + sum beta 1_W <= sigma 1_S + tau 1_T  (U in F_A, W in G_A), (Atot-sigma) b + (Btot-tau)(1-b) = 1,
with tau <= sigma + Btot ?  Mirror: B blocked just below lo_B with sigma' <= tau' + A'tot.
If one of the two always holds, neighbouring ranges cannot leave a gap (value-weighting argument, round 20 notes)."""
import numpy as np, sys, collections
from scipy.optimize import linprog
from po import setup, pareto, lp_interval
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); st = collections.Counter()
sh = lambda r: r / (1 + r); d = 1e-6
def best_cert(B, S, T, Fs, Gs, b, kind):
    # variables: alpha (|F|), beta (|G|), sigma, tau ; minimize slack of the lemma condition
    nF, nG = len(Fs), len(Gs); n = nF + nG + 2; m_ = B.shape[1]
    A_ub = np.hstack([Fs.T, Gs.T, -S[:, None], -T[:, None]]); b_ub = np.zeros(m_)
    A_eq = np.r_[np.full(nF, b), np.full(nG, 1 - b), -b, -(1 - b)][None]
    if kind == 'A': c = np.r_[np.zeros(nF), -np.ones(nG), -1, 1]      # tau - sigma - Btot
    else: c = np.r_[-np.ones(nF), np.zeros(nG), 1, -1]                 # sigma - tau - Atot
    r = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=[1], bounds=[(0, None)] * n, method='highs')
    if r.status == 3: return -np.inf
    if r.status: return None
    return r.fun
for it in range(N):
    v1 = rng.random(m) ** 2; v2 = rng.random(m) ** 2
    _, _, _, B, u1, u2 = setup(v1, v2); P = pareto(u1, u2); nb = len(B)
    for i, k in enumerate(P):
        iv = lp_interval(B, u1, u2, k)
        if iv is None: continue
        S = B[k]; T = 1 - S; comp = nb - 1 - k
        Fs = B[u1 > u1[k] + 1e-12]; Gs = B[u2 > u2[comp] + 1e-12]
        hi, lo = sh(iv[1]), sh(iv[0])
        if hi < 1 - 1e-6 and i < len(P) - 1:
            v = best_cert(B, S, T, Fs, Gs, min(hi + d, 1 - 1e-9), 'A'); st['A blocked above'] += 1
            if v is None: st['A: no cert?!'] += 1
            elif v <= 1e-9:
                st['A: lemma ok'] += 1
                if hi < u2[P[i + 1]] - 1e-7: st['A ok but hi_A < v2(S\') (derivation wrong!)'] += 1
            else: st['A: lemma FAILS'] += 1
        if lo > 1e-6 and i > 0:
            v = best_cert(B, S, T, Fs, Gs, max(lo - d, 1e-9), 'B'); st['B blocked below'] += 1
            if v is None: st['B: no cert?!'] += 1
            elif v <= 1e-9:
                st['B: lemma ok'] += 1
                if lo > u1[P[i - 1]] + 1e-7: st['B ok but lo_B > v1(S_prev) (derivation wrong!)'] += 1
            else: st['B: lemma FAILS'] += 1
print(m, dict(st))
