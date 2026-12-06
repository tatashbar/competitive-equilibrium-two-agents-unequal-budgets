"""Is the switching lemma purely combinatorial? Random cross-intersecting up-sets F, G (no additivity), S' in F, T in G,
S = M\\T not in F, T' = M\\S' not in G. Look for p >= 0, p != 0 with min_F p = p(S'), min_G p = p(T), p(S') >= p(S)."""
import numpy as np, itertools, sys
from scipy.optimize import linprog
m, N, seed, mode = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; rng = np.random.default_rng(seed)
B = np.array(list(itertools.product([0, 1], repeat=m)), dtype=bool); nb = len(B)
def upclose(gens):
    return np.array([any((B[k] >= g).all() for g in gens) for k in range(nb)])
st = dict(cases=0, ok=0, fail=0); ex = []
for n in range(N):
    if mode == 'additive':                       # threshold up-sets from random weights (sanity: should match)
        w1 = rng.exponential(1, m); w2 = rng.exponential(1, m)
        F = None
    gens = [B[rng.integers(1, nb)] for _ in range(rng.integers(1, 5))]
    F = upclose(gens)
    blocker = np.array([all((B[k] & B[j]).any() for j in range(nb) if F[j]) for k in range(nb)])
    G = blocker if rng.random() < 0.5 else (blocker & upclose([B[rng.integers(1, nb)] for _ in range(rng.integers(1, 4))]))
    for s2 in np.where(F)[0]:
        Sp = B[s2]; Tp = ~Sp
        if G[np.where((B == Tp).all(1))[0][0]]: continue
        for t in np.where(G)[0]:
            T = B[t]; S = ~T
            if F[np.where((B == S).all(1))[0][0]]: continue
            st['cases'] += 1
            # vars p (m); constraints p(U) - p(S') >= 0, p(W) - p(T) >= 0, p(S') - p(S) >= 0, sum p = 1
            rowsA = [-(B[u].astype(float) - Sp) for u in np.where(F)[0]] + [-(B[w].astype(float) - T) for w in np.where(G)[0]] + [-(Sp.astype(float) - S)]
            rs = linprog(np.zeros(m), A_ub=np.array(rowsA), b_ub=np.zeros(len(rowsA)), A_eq=np.ones((1, m)), b_eq=[1], bounds=[(0, None)] * m, method='highs')
            if rs.status == 0: st['ok'] += 1
            else:
                st['fail'] += 1
                if len(ex) < 3: ex.append(dict(Fmin=[np.where(g)[0].tolist() for g in gens], Sp=np.where(Sp)[0].tolist(), T=np.where(T)[0].tolist()))
            if st['cases'] > 20000: break
print(st); [print(e) for e in ex]
