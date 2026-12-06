import numpy as np, sys, time, json
from ce import coverage
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
rng = np.random.default_rng(seed); t0 = time.time(); found = 0
def gen():
    k = rng.integers(6)
    if k == 0: return rng.exponential(1, m), rng.exponential(1, m)
    if k == 1: return rng.dirichlet(np.ones(m)*0.3), rng.dirichlet(np.ones(m)*0.3)
    if k == 2:  # near-identical
        v = rng.exponential(1, m); return v, v*np.exp(rng.normal(0, .15, m))
    if k == 3:  # small integers, perturbed to be strict
        return rng.integers(1, 10, m) + rng.uniform(0, 1e-3, m), rng.integers(1, 10, m) + rng.uniform(0, 1e-3, m)
    if k == 4:  # opposite rankings
        v = np.sort(rng.exponential(1, m)); return v, v[::-1]*np.exp(rng.normal(0, .3, m))
    return np.exp(rng.normal(0, 2, m)), np.exp(rng.normal(0, 2, m))   # heavy dispersion
for g in range(N):
    v1, v2 = gen()
    gaps, ivs = coverage(v1, v2)
    big = [gp for gp in gaps if gp[1] - gp[0] > 1e-6]
    if big:
        found += 1
        print('GAP', json.dumps({'v1': list(v1), 'v2': list(v2), 'gaps': [list(map(float, g_)) for g_ in big]}), flush=True)
print(f'm={m}: {N} instances, {found} with a budget gap, {time.time()-t0:.0f}s', flush=True)
