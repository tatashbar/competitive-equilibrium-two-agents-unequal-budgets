"""Do 0/1 prices suffice for switching? For consecutive frontier splits A, B, search Z (nonempty) with p = 1_Z:
every U with v1(U) > a has |U & Z| >= |S' & Z|, every W with v2(W) > c' has |W & Z| >= |T & Z|, |X & Z| >= |Y & Z|."""
import numpy as np, sys, collections
from po import *
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
st = collections.Counter(); ex = []
Bb = None
for n in range(N):
    sd = rng.choice([0.6, 1.2, 2.0])
    _, v1, v2, B, u1, u2 = setup(np.exp(rng.normal(0, sd, m)), np.exp(rng.normal(0, sd, m)))
    Bi = B.astype(np.int64); nb = len(B); po = pareto(u1, u2)
    cnt = Bi @ Bi.T                                   # |U & Z| for all U, Z
    for ka, kb in zip(po, po[1:]):
        S, S2 = B[ka].astype(bool), B[kb].astype(bool); T = ~S
        F = u1 > u1[ka] + 1e-12; G = u2 > u2[nb - 1 - kb] + 1e-12
        tk = nb - 1 - ka
        X = (~S & S2); Y = (S & ~S2)
        xk = int((X * (1 << np.arange(m)[::-1])).sum()); yk = int((Y * (1 << np.arange(m)[::-1])).sum())
        okZ = (cnt[F].min(0) >= cnt[kb]) & (cnt[G].min(0) >= cnt[tk]) & (cnt[xk] >= cnt[yk])
        okZ[0] = False
        st['pairs'] += 1
        if okZ.any(): st['zero_one'] += 1
        else:
            st['no_zero_one'] += 1
            if len(ex) < 2: ex.append((np.round(v1, 3).tolist(), np.round(v2, 3).tolist(), S.astype(int).tolist(), S2.astype(int).tolist()))
print(f'm={m}:', dict(st)); [print(e) for e in ex]
