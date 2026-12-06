"""Adjacent-overlap test: for consecutive frontier splits A, B (by agent 1's value), is sup I_A >= inf I_B?
Reported separately for all consecutive pairs and for pairs that flank a window."""
import numpy as np, sys
from po import *
from window import windows
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
st = dict(pairs=0, both_nonempty=0, overlap=0, fail=0, A_empty=0, B_empty=0); ex = []
for n in range(N):
    sd = rng.choice([0.6, 1.2, 2.0])
    _, v1, v2, B, u1, u2 = setup(np.exp(rng.normal(0, sd, m)), np.exp(rng.normal(0, sd, m)))
    po = pareto(u1, u2); I = {k: lp_interval(B, u1, u2, k) for k in po}
    for ka, kb in zip(po, po[1:]):
        st['pairs'] += 1; IA, IB = I[ka], I[kb]
        if IA is None: st['A_empty'] += 1
        if IB is None: st['B_empty'] += 1
        if IA is None or IB is None: continue
        st['both_nonempty'] += 1
        if IA[1] >= IB[0] - 1e-9: st['overlap'] += 1
        else:
            st['fail'] += 1
            if len(ex) < 3: ex.append((np.round(IA, 4), np.round(IB, 4)))
print(f'm={m}:', st, ex)
