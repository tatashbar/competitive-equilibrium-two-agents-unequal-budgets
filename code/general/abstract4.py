"""Threshold version of the switching lemma, decoupled from Pareto optimality.
Two independent additive weights w1, w2 (generic integers). F = {U : w1(U) > w1(S)}, G = {W : w2(W) > w2(T')}.
Assume F, G cross-intersecting (no U in F with M\\U in G), T = M\\S in G, S' = M\\T' in F.
Claim: exists p >= 0, sum 1, with p(U) >= p(S') on F, p(W) >= p(T) on G, p(S') >= p(S)."""
import numpy as np, itertools, sys, collections
from scipy.optimize import linprog
m, N, seed, top = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]); rng = np.random.default_rng(seed)
B = np.array(list(itertools.product([0, 1], repeat=m)), dtype=float); full = len(B) - 1
st = collections.Counter(); ex = []
for n in range(N):
    w1 = rng.integers(1, top, m); w2 = rng.integers(1, top, m)
    W1 = B @ w1; W2 = B @ w2
    if len(set(W1)) < len(W1) or len(set(W2)) < len(W2): st['nongeneric'] += 1; continue
    comp = full - np.arange(len(B))          # index of complement
    s = rng.integers(0, len(B)); F = W1 > W1[s]
    if not F.any(): continue
    need = W2[comp[F]].max()                  # T' threshold must be >= this for cross-intersection
    cand = np.where((W2 >= need) & (W2 < W2[comp[s]]) & F[comp])[0]
    if len(cand) == 0: st['nocand'] += 1; continue
    tp = rng.choice(cand); G = W2 > W2[tp]
    Sp = B[comp[tp]]; S = B[s]; T = B[comp[s]]
    rows = np.vstack([-(B[F] - Sp), -(B[G] - T), -(Sp - S)[None]])
    rs = linprog(np.zeros(m), A_ub=rows, b_ub=np.zeros(len(rows)), A_eq=np.ones((1, m)), b_eq=[1], bounds=[(0, None)] * m, method='highs')
    st['cases'] += 1; st['tight' if W2[tp] == need else 'slack'] += 1
    if rs.status: st['fail'] += 1; ex.append((w1.tolist(), w2.tolist(), np.where(S)[0].tolist(), np.where(Sp)[0].tolist(), bool(W2[tp] == need)))
print(f'm={m}', dict(st)); [print(e) for e in ex[:4]]
