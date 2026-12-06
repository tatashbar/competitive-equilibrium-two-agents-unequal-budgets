"""(1,0) case: S' = S + x. Which low-dimensional price families always work?"""
import numpy as np, itertools, sys, collections
from scipy.optimize import linprog
m, N, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
B = np.array(list(itertools.product([0, 1], repeat=m)), dtype=float); full = len(B) - 1; comp = full - np.arange(len(B))
st = collections.Counter(); ex = []
def feas(rows, basis):   # p = basis^T theta, theta >= 0, sum p = 1
    A = rows @ basis.T; s = basis.sum(1)
    r = linprog(np.zeros(len(basis)), A_ub=A, b_ub=np.zeros(len(A)), A_eq=s[None], b_eq=[1], bounds=[(0, None)] * len(basis), method='highs')
    return r.status == 0
while st['cases'] < N:
    w1 = rng.random(m); w2 = rng.random(m); w1 /= w1.sum(); w2 /= w2.sum()
    W1 = B @ w1; W2 = B @ w2
    s = rng.integers(1, full); F = W1 > W1[s] + 1e-12
    if not F.any(): continue
    need = W2[comp[F]].max(); u = np.where(F & (W2[comp] >= need - 1e-12))[0][0]   # S' = u
    if W2[comp[s]] <= need + 1e-12: continue          # T must be in G
    S, Sp = B[s].astype(bool), B[u].astype(bool)
    if not (Sp.sum() == S.sum() + 1 and (S <= Sp).all()): continue
    x = np.where(Sp & ~S)[0][0]; T = ~S; Tp = ~Sp
    G = W2 > need + 1e-12
    rows = np.vstack([-(B[F] - Sp), -(B[G] - T), -(Sp.astype(float) - S)[None]])
    st['cases'] += 1
    ex_ = np.eye(m)[x]
    fams = {'full': np.eye(m), 'px=0': np.eye(m)[[i for i in range(m) if i != x]], 'px=0,r>0': None,
            'w1,w2,ex': np.vstack([w1, w2, ex_]),
            'w1|S,w2|Tp,ex': np.vstack([w1 * S, w2 * Tp, ex_]),
            'w1|S,w2|S,w1|Tp,w2|Tp,ex': np.vstack([w1 * S, w2 * S, w1 * Tp, w2 * Tp, ex_]),
            'w2|S,w1|Tp,ex': np.vstack([w2 * S, w1 * Tp, ex_]),
            'min/max blocks': np.vstack([np.minimum(w1, w2) * S, np.maximum(w1, w2) * S, np.minimum(w1, w2) * Tp, np.maximum(w1, w2) * Tp, ex_])}
    fams.pop('px=0,r>0')
    for k, bas in fams.items():
        if not feas(rows, bas): st['fail ' + k] += 1
print(f'm={m}', dict(st))
