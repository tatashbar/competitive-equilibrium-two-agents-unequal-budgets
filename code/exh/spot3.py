import numpy as np, sys
sys.path.insert(0, '..')
from ce import coverage
sys.argv = ['x', '5', '400', '7']
exec(open('spot.py').read().split('fails = {}')[0])
rng = np.random.default_rng(7)
for n in range(400):
    v1 = np.exp(rng.normal(0, 1.5, m)); v2 = np.exp(rng.normal(0, 1.5, m)) if n % 3 else v1 * np.exp(rng.normal(0, .1, m))
    if n in (43, 325):
        print(n, repr(v1.tolist()), repr(v2.tolist()))
        g, iv = coverage(v1, v2); print(' gaps', g)
        for x in iv: print('  ', round(x[0], 6), round(x[1], 6), x[2])
        u1 = B @ v1; print(' sorted bundle values agent1', np.sort(u1)[-8:])
