"""Among nontrivial case II pairs where B is not an equilibrium at max(a,s): how often is S' a single good disjoint from S,
and how often does A reach 1/2 (hi_A >= 1/2)? Also: which rescue (D1 lo_B<=beta*, D4 hi_A>=min(a',s')) applies."""
import numpy as np, sys, collections
from po import setup, pareto, lp_interval
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
sh = lambda r: r / (1 + r); c = collections.Counter()
for it in range(N):
    v1 = rng.random(m) ** rng.choice([1, 2, 3, 4]); v2 = rng.random(m) ** rng.choice([1, 2, 3, 4])
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2); iv = [lp_interval(B, u1, u2, k) for k in P]
    for i in range(len(P) - 1):
        k, k2 = P[i], P[i + 1]; a, s, ap, sp = u1[k], u2[k], u1[k2], u2[k2]
        if sp > 0.5 or max(a, s) >= min(ap, sp): continue
        c['nontrivial'] += 1; hA = sh(iv[i][1]); lB = sh(iv[i + 1][0])
        if lB <= max(a, s) + 1e-9: continue
        c['D3 fails'] += 1; S, Sp = B[k], B[k2]
        single = Sp.sum() == 1 and (S * Sp).sum() == 0
        c['single new good'] += single; c['hiA>=1/2'] += hA >= 0.5 - 1e-9
        c['D4 rescues'] += hA >= min(ap, sp) - 1e-9; c['D1 rescues'] += lB <= sp / (1 + sp - s) + 1e-9
        c['only D1'] += (hA < min(ap, sp) - 1e-9)
print('m', m, dict(c))
