import numpy as np, itertools, pickle, sys
m = int(sys.argv[1]); X = pickle.load(open(f'orders{m}.pkl', 'rb'))
B = np.array(list(itertools.product([0, 1], repeat=m)))     # bundle index k -> 0/1 vector; bit layout fixed
nb = len(B); w = 1 << np.arange(nb, dtype=np.int64)
def upmasks(x):
    u = B @ x
    return np.array([int(((u > u[k]).astype(np.int64) * w).sum()) for k in range(nb)], dtype=np.int64)
sorted_up = np.array([upmasks(x) for x in X])                 # 516 x 32
perms = list(itertools.permutations(range(m)))
lab = np.array([upmasks(x[list(p)]) for x in X for p in perms])
print('sorted', sorted_up.shape, 'labeled', lab.shape, 'distinct labeled orders', len({tuple(r) for r in lab}))
n1 = [len(set(sorted_up[:, k])) for k in range(nb)]; n2 = [len(set(lab[:, k])) for k in range(nb)]
comp = [nb - 1 - k for k in range(nb)]   # complement index (bits reversed? check)
print('n1', n1); print('n2', n2)
print('LP combos', sum(n1[k] * n2[nb-1-k] for k in range(nb)))
pickle.dump((B, sorted_up, lab), open(f'up{m}.pkl', 'wb'))
