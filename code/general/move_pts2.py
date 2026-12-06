"""Round 30: single-good moves (S' = S + x). New explicit points: A clears at share sA = s/(1-w2) (p = v2/s off x, x free);
B clears at share gamma* = a/(1+a-a') (q = v1/a off x, x free). Does max(A points) >= min(B points) always?
A points: a, s, beta*, sA.  B points: a', s', alpha*, gamma*. Also verify against exact LP ranges."""
import numpy as np, sys, collections
from po import setup, pareto, lp_interval
m, Nit, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); c = collections.Counter(); shown = 0
sh = lambda r: r / (1 + r)
for it in range(Nit):
    v1 = rng.random(m) ** rng.choice([1, 2, 3, 4]); v2 = rng.random(m) ** rng.choice([1, 2, 3, 4])
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2)
    for i in range(len(P) - 1):
        k, k2 = P[i], P[i + 1]; S, Sp = B[k], B[k2]; a, s, ap, sp = u1[k], u2[k], u1[k2], u2[k2]
        if S.sum() == 0 or Sp.sum() == m or (S * (1 - Sp)).sum() > 0: continue
        w2 = sp - s; c['moves'] += 1
        Apts = dict(a=a, s=s, beta=sp / (1 + sp - s), sA=s / (1 - w2)); Bpts = dict(ap=ap, sp=sp, alpha=ap / (1 + ap - a), gam=a / (1 + a - ap))
        IA = lp_interval(B, u1, u2, k); IB = lp_interval(B, u1, u2, k2)
        hiA, loB = sh(IA[1]), sh(IB[0])
        for nm, v in Apts.items(): assert v <= hiA + 1e-5, (nm, v, hiA)
        for nm, v in Bpts.items(): assert v >= loB - 1e-5, (nm, v, loB)
        nt = sp <= .5 and max(a, s) < min(ap, sp); c['nontrivII'] += nt
        ok = max(Apts.values()) >= min(Bpts.values()) - 1e-12; c['nt explicit ok'] += nt and ok
        c['explicit ok'] += ok
        if not ok:
            c['fail'] += 1; c['fail half'] += bool(loB <= .5 + 1e-7 and hiA >= .5 - 1e-7); xg = int(np.nonzero(Sp - S)[0][0]); c['fail x top2'] += bool(v2[xg] >= v2.max() - 1e-12); c['fail x top1'] += bool(v1[xg] >= v1.max() - 1e-12)
            Tp = 1 - Sp; S1 = bool(((v2 >= sp - 1e-12) * Tp).sum() > 0); S1m = bool(((v1 >= 1 - a - 1e-12) * S).sum() > 0); cI = bool(a < .5 < sp or s < .5 < ap); c['fail S1'] += S1; c['fail S1m'] += S1m; c['fail caseI'] += cI; c['fail covered'] += S1 or S1m or cI
            if not (S1 or S1m or cI): print('  UNCOVERED hiA loB a s ap sp', round(hiA, 4), round(loB, 4), round(a, 3), round(s, 3), round(ap, 3), round(sp, 3))
            if 0: print('  fail hiA loB a s ap sp', round(hiA, 4), round(loB, 4), round(a, 3), round(s, 3), round(ap, 3), round(sp, 3))
            if shown < 0:
                shown += 1; print(f'a={a:.4f} s={s:.4f} a\'={ap:.4f} s\'={sp:.4f} hiA={hiA:.4f} loB={loB:.4f}', {k_: round(v, 4) for k_, v in Apts.items()}, {k_: round(v, 4) for k_, v in Bpts.items()})
print('m', m, dict(c))
