"""Case II pairs (s' <= 1/2): for each pair of 2-parameter families (A: v_i on S, v_j on T; B: v_k on S', v_l on T'),
count how often their ranges meet. Find which family pairs are needed."""
import numpy as np, sys, collections
from po import setup, pareto, lp_interval
from famtest_lib import fam
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
sh = lambda r: r / (1 + r)
names = {(0, 2): 'v1|v1', (0, 3): 'v1|v2', (1, 2): 'v2|v1', (1, 3): 'v2|v2'}
ok = collections.Counter(); cnt = 0; none = 0; solo = collections.Counter()
for it in range(N):
    v1 = rng.random(m) ** rng.choice([1, 2, 3]); v2 = rng.random(m) ** rng.choice([1, 2, 3])
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2)
    for i in range(len(P) - 1):
        if u2[P[i + 1]] > 0.5: continue
        cnt += 1
        RA = {n: fam(B, v1, v2, u1, u2, P[i], mk) for mk, n in names.items()}
        RB = {n: fam(B, v1, v2, u1, u2, P[i + 1], mk) for mk, n in names.items()}
        good = [(x, y) for x in RA for y in RB if RA[x] and RB[y] and max(RA[x][0], RB[y][0]) <= min(RA[x][1], RB[y][1]) + 1e-9]
        for g in good: ok[g] += 1
        if not good: none += 1
        if len(good) == 1: solo[good[0]] += 1
print('m', m, 'case II pairs', cnt, 'no family pair works', none)
print(' most common:', ok.most_common(6)); print(' only-one-works:', solo.most_common(6))
