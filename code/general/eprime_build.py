"""Round 33: take Pareto splits where E' fails, add a good x with v1(x) = a - m1 - eps, v2(x) = m2 - s - eps, and test the
full market: are A = (S, T+x), B = (S+x, T) consecutive Pareto splits? Do the full equilibrium ranges overlap?
Also the free-good ranges."""
import numpy as np, sys, collections
from po import setup, pareto, lp_interval
from eprime import check
from xfree import interval_fixed
sh = lambda r: r / (1 + r)
m, Nit, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); c = collections.Counter()
for it in range(Nit):
    if it % 2: base = rng.choice([1, 1, .3, .05], m); v1 = base * (1 + .1 * rng.standard_normal(m)) ** 2; v2 = rng.permutation(base) * (1 + .1 * rng.standard_normal(m)) ** 2
    else: v1 = rng.random(m) ** rng.choice([1, 2, 3, 4]); v2 = rng.random(m) ** rng.choice([1, 2, 3, 4])
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    for k in pareto(u1, u2):
        S = B[k]
        if S.sum() == 0 or S.sum() == m: continue
        lA, hB, a, s, m1, m2 = check(v1, v2, B, u1, u2, S)
        if lA is None or hB is None or lA <= hB + 1e-9: continue
        c['Eprime fails'] += 1
        for frac in (0.999, 0.9, 0.7, 0.5):
            w1 = (a - m1) * frac; w2 = (m2 - s) * frac
            V1 = np.r_[v1, w1]; V2 = np.r_[v2, w2]; M = m + 1
            _, n1, n2, BB, U1, U2 = setup(V1, V2)
            if len(set(np.round(U1, 12))) < len(U1) or len(set(np.round(U2, 12))) < len(U2): continue
            P = pareto(U1, U2); SA = np.r_[S, 0]; SB = np.r_[S, 1]
            idx = {tuple(BB[q].astype(int)): q for q in range(len(BB))}; ka, kb = idx[tuple(SA.astype(int))], idx[tuple(SB.astype(int))]
            if ka not in P or kb not in P or P.index(kb) != P.index(ka) + 1: c[f'not consecutive {frac}'] += 1; continue
            c[f'consecutive {frac}'] += 1
            FA = lp_interval(BB, U1, U2, ka); FB = lp_interval(BB, U1, U2, kb)
            XA = interval_fixed(BB, U1, U2, ka, m); XB = interval_fixed(BB, U1, U2, kb, m)
            full_ok = FA is not None and FB is not None and FA[1] >= FB[0] - 1e-9
            xf_ok = XA is not None and XB is not None and XA[1] >= XB[0] - 1e-9
            c[f'full overlap {frac}'] += full_ok; c[f'xfree overlap {frac}'] += xf_ok
            if not xf_ok or not full_ok:
                print('  frac', frac, 'full', full_ok, 'xfree', xf_ok, 'hiA', FA and round(sh(FA[1]), 4), 'loB', FB and round(sh(FB[0]), 4), 'V1', np.round(n1, 5).tolist(), 'V2', np.round(n2, 5).tolist(), 'S', np.nonzero(S)[0].tolist(), flush=True)
print('m', m, dict(c))
