"""Nontrivial case II pairs where B is NOT an equilibrium at b0 = max(a,s). Print B's blocking certificate at b0 and the
other disjuncts. Labels: goods marked by region SS'(both), ST'(moved to agent 2), TS'(moved to agent 1), TT'."""
import numpy as np, sys
from po import setup, pareto, lp_interval
from certlib import cert
m, N, seed, show = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); rng = np.random.default_rng(seed)
sh = lambda r: r / (1 + r); k_ = 0
for it in range(N):
    v1 = rng.random(m) ** rng.choice([1, 2, 3, 4]); v2 = rng.random(m) ** rng.choice([1, 2, 3, 4])
    _, v1, v2, B, u1, u2 = setup(v1, v2); nb = len(B)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2); iv = [lp_interval(B, u1, u2, k) for k in P]
    for i in range(len(P) - 1):
        k, k2 = P[i], P[i + 1]; a, s, ap, sp = u1[k], u2[k], u1[k2], u2[k2]
        if sp > 0.5 or max(a, s) >= min(ap, sp): continue
        hA = sh(iv[i][1]); lB = sh(iv[i + 1][0]); b0 = max(a, s)
        if lB <= b0 + 1e-9: continue
        S, Sp = B[k], B[k2]
        reg = lambda g: ('a' if S[g] and Sp[g] else 'd' if S[g] else 'e' if Sp[g] else 't')
        lab = lambda X: ''.join(reg(g) for g in range(m) if X[g]) or '-'
        be = sp / (1 + sp - s); al = ap / (1 + ap - a)
        print(f'--- a={a:.3f} s={s:.3f} a\'={ap:.3f} s\'={sp:.3f} hiA={hA:.4f} loB={lB:.4f} b0={b0:.4f} beta*={be:.4f} alpha*={al:.4f}  goods: ' +
              ' '.join(f'{reg(g)}({v1[g]:.3f},{v2[g]:.3f})' for g in range(m)))
        T = 1 - Sp; comp = nb - 1 - k2; Fs = B[u1 > u1[k2] + 1e-12]; Gs = B[u2 > u2[comp] + 1e-12]
        x = cert(Sp, T, Fs, Gs, b0 - 1e-6 if b0 > 1e-6 else b0, 'B').x; nF = len(Fs)
        print(f'  B blocked at b0: sigma\'={x[-2]:.3f} tau\'={x[-1]:.3f}')
        for j in np.where(x[:nF] > 1e-7)[0]: print(f'     agent1 {lab(Fs[j])} w={x[j]:.3f}')
        for j in np.where(x[nF:-2] > 1e-7)[0]: print(f'     agent2 {lab(Gs[j])} w={x[nF + j]:.3f}')
        k_ += 1
        if k_ >= show: sys.exit()
