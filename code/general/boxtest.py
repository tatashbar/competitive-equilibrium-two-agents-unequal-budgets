"""Round 35: boxfail-style generator of hard one-good moves (worst-case windows for x); test half-shared families."""
import numpy as np, itertools, sys
from po import setup, pareto
src = open('jointvar.py').read().split('m = int(sys.argv[1])')[0]; exec(src)
n, N, seed, FF = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]); rng = np.random.default_rng(seed)
Bn = np.array(list(itertools.product([0, 1], repeat=n)), dtype=float)
tot = dict(pairs=0, shared=0, full=0, G1=0, G2=0, S0=0, T0=0, Sx=0, Tx=0)
for it in range(N):
    w1 = rng.random(n) ** rng.choice([1, 2, 3]); w2 = rng.random(n) ** rng.choice([1, 2, 3]); W1 = Bn @ w1; W2 = Bn @ w2
    po0 = [k for k in range(len(Bn)) if not ((W1 > W1[k]) & (W2 < W2[k])).any()]
    k = rng.choice(po0); S = Bn[k]
    a1 = W1[k] - W1[W2 < W2[k]]; a2 = W2[W1 > W1[k]] - W2[k]
    if not len(a1) or not len(a2): continue
    f = FF * rng.uniform(.9, 1) if rng.random() < .5 else FF
    v1 = np.r_[w1, f * a1.min()]; v2 = np.r_[w2, f * a2.min()]
    m, nv1, nv2, B, u1, u2 = setup(v1, v2); P = pareto(u1, u2)
    Sx = np.r_[S, 0]; Spx = np.r_[S, 1]
    kA = int(np.where((B == Sx).all(1))[0][0]); kB = int(np.where((B == Spx).all(1))[0][0])
    if kA not in P or kB not in P or P.index(kB) != P.index(kA) + 1 or S.sum() == 0: continue
    x = n; Sj = [j for j in range(m) if Sx[j]]; Tj = [j for j in range(m) if not Spx[j]]
    tot['pairs'] += 1
    r = dict(shared=feas(B, u1, u2, kA, kB, list(range(m)), []), full=feas(B, u1, u2, kA, kB, [], []),
             G1=feas(B, u1, u2, kA, kB, Sj, []), G2=feas(B, u1, u2, kA, kB, Tj, []),
             S0=feas(B, u1, u2, kA, kB, Sj, [m + x]), T0=feas(B, u1, u2, kA, kB, Tj, [x]),
             Sx=feas(B, u1, u2, kA, kB, Sj + [x], []), Tx=feas(B, u1, u2, kA, kB, Tj + [x], []))
    for kk, vv in r.items(): tot[kk] += vv
    if not (r['G1'] and r['G2'] and r['S0'] and r['T0']): print('MISS', r, list(v1), list(v2), Sj, flush=True)
print(n, FF, tot, flush=True)
