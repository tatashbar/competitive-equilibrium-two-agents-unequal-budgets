"""Which property of additive preferences does the switching lemma need? Abstract tests on m goods.
F = agent-1 'improving' up-set, G = agent-2 'improving' up-set, cross-intersecting; S top/maximal non-member of F,
T' maximal non-member of G, S' = M\\T' in F, T = M\\S in G. Classes:
  'maximal': only require S + i in F for all i not in S, T' + i in G for all i not in T'.
  'complete': F shifted w.r.t. an item order pi1 (swap an item for a pi1-better one stays in F), G w.r.t. pi2."""
import numpy as np, itertools, sys, collections
from scipy.optimize import linprog
m, N, seed, cls = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; rng = np.random.default_rng(seed)
B = np.array(list(itertools.product([0, 1], repeat=m)), dtype=bool); nb = len(B); w = 1 << np.arange(m)[::-1]
idx = lambda v: int((v * w).sum())
def upclose(F):
    F = F.copy()
    for k in sorted(range(nb), key=lambda k: B[k].sum()):
        if F[k]:
            for i in range(m):
                if not B[k][i]: F[idx(B[k] | (np.arange(m) == i))] = True
    return F
def shiftclose(F, pi):   # pi[0] best item; if U in F and j in U, i not in U, i better than j -> U - j + i in F
    rank = np.argsort(pi); F = F.copy(); changed = True
    while changed:
        changed = False
        for k in np.where(F)[0]:
            U = B[k]
            for j in np.where(U)[0]:
                for i in np.where(~U)[0]:
                    if rank[i] < rank[j]:
                        V = U.copy(); V[j] = False; V[i] = True; kk = idx(V)
                        if not F[kk]: F[kk] = True; changed = True
        F = upclose(F)
    return F
def largest_shifted_inside(H, pi):  # largest family inside H closed under adding items and swapping an item for a pi-better one
    rank = np.argsort(pi); out = H.copy(); changed = True
    while changed:
        changed = False
        for k in np.where(out)[0]:
            U = B[k]; succ = [idx(U | (np.arange(m) == i)) for i in np.where(~U)[0]]
            for j in np.where(U)[0]:
                for i in np.where(~U)[0]:
                    if rank[i] < rank[j]:
                        V = U.copy(); V[j] = False; V[i] = True; succ.append(idx(V))
            if any(not out[q] for q in succ): out[k] = False; changed = True
    return out
st = collections.Counter(); ex = []
for n in range(N):
    gens = np.zeros(nb, bool)
    for _ in range(rng.integers(1, 5)): gens[rng.integers(1, nb)] = True
    F = upclose(gens)
    pi1 = rng.permutation(m); pi2 = rng.permutation(m)
    if cls == 'complete': F = shiftclose(F, pi1)
    blocker = np.array([not any(F[j] and not (B[k] & B[j]).any() for j in range(nb)) for k in range(nb)])
    G = blocker.copy()
    if rng.random() < 0.6:
        H = upclose(np.eye(nb, dtype=bool)[rng.integers(1, nb)] | np.eye(nb, dtype=bool)[rng.integers(1, nb)]); G = G & H
    if cls == 'complete': G = largest_shifted_inside(G, pi2)
    if not F.any() or not G.any() or F[0] or G[0]: continue
    for s in np.where(~F)[0]:
        S = B[s]
        if not all(F[idx(S | (np.arange(m) == i))] for i in range(m) if not S[i]): continue      # S maximal non-member
        T = ~S
        if not G[idx(T)]: continue
        for tp in np.where(~G)[0]:
            Tp = B[tp]
            if not all(G[idx(Tp | (np.arange(m) == i))] for i in range(m) if not Tp[i]): continue  # T' maximal non-member
            Sp = ~Tp
            if not F[idx(Sp)]: continue
            st['cases'] += 1
            rows = [-(B[u].astype(float) - Sp) for u in np.where(F)[0]] + [-(B[g].astype(float) - T) for g in np.where(G)[0]] + [-(Sp.astype(float) - S)]
            rs = linprog(np.zeros(m), A_ub=np.array(rows), b_ub=np.zeros(len(rows)), A_eq=np.ones((1, m)), b_eq=[1], bounds=[(0, None)] * m, method='highs')
            st['ok' if rs.status == 0 else 'fail'] += 1
            if rs.status and len(ex) < 2: ex.append((np.where(S)[0].tolist(), np.where(Sp)[0].tolist(), [np.where(B[k])[0].tolist() for k in np.where(F)[0]][:12]))
print(cls, f'm={m}', dict(st)); [print(e) for e in ex]
