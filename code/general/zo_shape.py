"""0/1 switching prices by shape of the move (|X|, |Y|), and for |X|=1, Y empty: test candidate canonical sets Z."""
import numpy as np, sys, collections
from po import *
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
st = collections.Counter(); cand = collections.Counter(); w = (1 << np.arange(m)[::-1])
for n in range(N):
    sd = rng.choice([0.6, 1.2, 2.0])
    _, v1, v2, B, u1, u2 = setup(np.exp(rng.normal(0, sd, m)), np.exp(rng.normal(0, sd, m)))
    Bi = B.astype(np.int64); nb = len(B); po = pareto(u1, u2); cnt = Bi @ Bi.T
    for ka, kb in zip(po, po[1:]):
        S, S2 = B[ka].astype(bool), B[kb].astype(bool); X = ~S & S2; Y = S & ~S2
        F = u1 > u1[ka] + 1e-12; G = u2 > u2[nb - 1 - kb] + 1e-12; tk = nb - 1 - ka
        xk = int((X * w).sum()); yk = int((Y * w).sum())
        okZ = (cnt[F].min(0) >= cnt[kb]) & (cnt[G].min(0) >= cnt[tk]) & (cnt[xk] >= cnt[yk]); okZ[0] = False
        shape = (int(X.sum()), int(Y.sum()))
        st[(shape, bool(okZ.any()))] += 1
        if shape == (1, 0):
            x = int(np.where(X)[0][0]); Tp = ~S2
            # candidates
            def idx(mask): return int((mask * w).sum())
            cands = {'{x}': X, 'all': np.ones(m, bool), 'S+x': S2, 'T': ~S,
                     'x + T-items with v2 > v2(x)': X | (Tp & (v2 > v2[x])),
                     'x + S-items with v1 > v1(x)': X | (S & (v1 > v1[x])),
                     'x + T-items v2>v2x + S-items v1>v1x': X | (Tp & (v2 > v2[x])) | (S & (v1 > v1[x]))}
            for name, Z in cands.items(): cand[name] += bool(okZ[idx(Z)])
            cand['total'] += 1
print(f'm={m}'); [print(' ', k, v) for k, v in sorted(st.items())]; print(dict(cand))
