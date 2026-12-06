"""Which structured price families always give a switching price? p = sum over blocks of (alpha_k v1 + beta_k v2) on block k."""
import numpy as np, sys, collections
from scipy.optimize import linprog
from po import *
def feasible(Bf, nb, ka, kb, F, G, basis):
    m = Bf.shape[1]; K = basis.shape[0]                 # p = theta @ basis, theta >= 0
    rows = []; rhs = []
    def P(vec): return basis @ vec                      # cost of bundle vector as linear form in theta
    # homogeneous: p(U) >= p(S') for U in F, p(W) >= p(T) for W in G, p(S') >= p(S), sum theta-normalized p(M) = 1
    for u in np.where(F)[0]: rows.append(-(P(Bf[u]) - P(Bf[kb]))); rhs.append(0)
    for w in np.where(G)[0]: rows.append(-(P(Bf[w]) - P(Bf[nb - 1 - ka]))); rhs.append(0)
    rows.append(-(P(Bf[kb]) - P(Bf[ka]))); rhs.append(0)
    rs = linprog(np.zeros(K), A_ub=np.array(rows), b_ub=np.array(rhs, float), A_eq=P(np.ones(m))[None, :], b_eq=[1], bounds=[(0, None)] * K, method='highs')
    return rs.status == 0
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); st = collections.Counter()
for n in range(N):
    sd = rng.choice([0.6, 1.2, 2.0])
    _, v1, v2, B, u1, u2 = setup(np.exp(rng.normal(0, sd, m)), np.exp(rng.normal(0, sd, m)))
    Bf = B.astype(float); nb = len(B); po = pareto(u1, u2)
    for ka, kb in zip(po, po[1:]):
        S, S2 = B[ka].astype(bool), B[kb].astype(bool)
        blocks = {'SS': S & S2, 'X': ~S & S2, 'Y': S & ~S2, 'TT': ~S & ~S2}
        F = u1 > u1[ka] + 1e-12; G = u2 > u2[nb - 1 - kb] + 1e-12
        fam = {}
        fam['v1 on S\', v2 on T\''] = np.array([v1 * S2, v2 * ~S2])
        fam['v1 on S, v2 on T'] = np.array([v1 * S, v2 * ~S])
        fam['per-block v1,v2 (8 params)'] = np.array([v * blk for blk in blocks.values() for v in (v1, v2) if blk.any()])
        fam['per-block v1,v2,1 (12 params)'] = np.array([v * blk for blk in blocks.values() for v in (v1, v2, np.ones(m)) if blk.any()])
        st['pairs'] += 1
        for name, basis in fam.items(): st[name] += feasible(Bf, nb, ka, kb, F, G, basis)
print(f'm={m}:', dict(st))
