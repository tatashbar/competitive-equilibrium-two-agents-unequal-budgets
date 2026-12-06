import numpy as np, sys
sys.argv = ['x', '5', '400', '7']
exec(open('spot.py').read().split('fails = {}')[0])
rng = np.random.default_rng(7)
for n in range(400):
    v1 = np.exp(rng.normal(0, 1.5, m)); v2 = np.exp(rng.normal(0, 1.5, m)) if n % 3 else v1 * np.exp(rng.normal(0, .1, m))
    bad = [str(r) for r in R if r != 1 and not ce_exists(v1, v2, float(r))]
    if bad:
        u1 = B @ v1; u2 = B @ v2
        g1 = np.sort(np.diff(np.sort(u1)))[:2]; g2 = np.sort(np.diff(np.sort(u2)))[:2]
        print(n, bad, 'v1', np.round(v1, 4).tolist(), 'v2', np.round(v2, 4).tolist(), 'min bundle gaps', g1, g2)
