"""Nontrivial case II: s' <= 1/2 and max(a,s) < min(a',s'). Disjuncts: D1 lo_B <= beta*=s'/(1+s'-s); D2 hi_A >= alpha*=a'/(1+a'-a);
D3 lo_B <= max(a,s); D4 hi_A >= min(a',s'). Count each alone and key combinations."""
import numpy as np, sys, collections
from po import setup, pareto, lp_interval
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
sh = lambda r: r / (1 + r); n = 0; pat = collections.Counter(); ex = collections.defaultdict(list)
for it in range(N):
    v1 = rng.random(m) ** rng.choice([1, 2, 3]); v2 = rng.random(m) ** rng.choice([1, 2, 3])
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2); iv = [lp_interval(B, u1, u2, k) for k in P]
    for i in range(len(P) - 1):
        k, k2 = P[i], P[i + 1]; a, s, ap, sp = u1[k], u2[k], u1[k2], u2[k2]
        if sp > 0.5 or max(a, s) >= min(ap, sp): continue
        n += 1; hA = sh(iv[i][1]); lB = sh(iv[i + 1][0])
        al = ap / (1 + ap - a); be = sp / (1 + sp - s)
        d = (lB <= be + 1e-9, hA >= al - 1e-9, lB <= max(a, s) + 1e-9, hA >= min(ap, sp) - 1e-9)
        pat[d] += 1
        if len(ex[d]) < 3: ex[d].append(tuple(round(float(x), 4) for x in (a, s, ap, sp, al, be, hA, lB)))
print('m', m, 'nontrivial case II', n)
for d, c in pat.most_common(): print('  D1..D4', d, c, ex[d][:2])
