"""Union of the v1 gamma*-shared price and its agent-2 mirror (v2 version, with agent 2's bundles T' -> T, gained goods
N = S' - S again). Mirror: q = (beta/c')(v2 - d), beta = c'/(1+c'-c), c = 1-s, c' = 1-s', d on N, 0<=d<=v2, d(N) = c - c',
d(Y & N) <= v2(Y) - c' for every Y with v2(Y) > c'. Agent 1's budget is 1 - beta. Coverage by type, nontrivial case II too."""
import numpy as np, sys, collections
from scipy.optimize import linprog
from po import setup, pareto
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); c = collections.Counter()
def feas(v, u, lev, Nn, tot):
    X = B[u > lev + 1e-12]
    r = linprog(np.zeros(m), A_ub=X * Nn, b_ub=X @ v - lev + 1e-13, A_eq=[Nn], b_eq=[tot], bounds=[(0, v[j] if Nn[j] else 0) for j in range(m)], method='highs')
    return r.status == 0
for it in range(N):
    v1 = rng.random(m) ** rng.choice([1, 2, 3, 4]); v2 = rng.random(m) ** rng.choice([1, 2, 3, 4])
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2)
    for i in range(len(P) - 1):
        k, k2 = P[i], P[i + 1]; S, Sp = B[k], B[k2]; a, s, ap, sp = u1[k], u2[k], u1[k2], u2[k2]
        if S.sum() == 0 or Sp.sum() == m: continue
        Nn = Sp * (1 - S); L = S * (1 - Sp)
        typ = 'one-good swap' if (Sp.sum() == 1 and L.sum() == S.sum()) else ('gain only' if L.sum() == 0 else ('full swap' if (S * Sp).sum() == 0 else 'mixed'))
        if sp <= .5 and max(a, s) < min(ap, sp): typ += ' [nontriv II]'
        f1 = feas(v1, u1, a, Nn, ap - a); f2 = feas(v2, u2, 1 - sp, Nn, sp - s)
        c[typ] += 1; c[typ + ' v1'] += f1; c[typ + ' v2'] += f2; c[typ + ' either'] += f1 or f2
print('m', m); [print('  ', k, v) for k, v in sorted(c.items())]
