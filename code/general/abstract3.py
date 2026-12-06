"""Diagnose abstract 'complete' failures: is each family really up-closed and shifted, and is it a weighted threshold family
with S (resp. T') as top non-member? If both were weighted, the case would be a genuine market counterexample."""
import numpy as np, sys, collections, itertools
from scipy.optimize import linprog
exec(open('abstract2.py').read().split('st = collections.Counter()')[0].replace('m, N, seed, cls = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]; rng = np.random.default_rng(seed)', 'm, N, seed, cls = 5, 300, 2, "complete"; rng = np.random.default_rng(seed)'))
def is_up(F): return all(F[idx(B[k] | (np.arange(m) == i))] for k in np.where(F)[0] for i in range(m))
def is_shifted(F, pi):
    rank = np.argsort(pi)
    for k in np.where(F)[0]:
        U = B[k]
        for j in np.where(U)[0]:
            for i in np.where(~U)[0]:
                if rank[i] < rank[j]:
                    V = U.copy(); V[j] = False; V[i] = True
                    if not F[idx(V)]: return False
    return True
def weighted_top(F, top):
    # v > 0, v(U) >= v(top) + 1 for U in F, v(U) <= v(top) for U not in F
    rows = []; rhs = []
    for k in range(nb):
        d = B[k].astype(float) - B[top]
        if F[k]: rows.append(-d); rhs.append(-1)
        else: rows.append(d); rhs.append(0)
    rs = linprog(np.zeros(m), A_ub=np.array(rows), b_ub=np.array(rhs, float), bounds=[(1e-3, None)] * m, method='highs')
    return rs.status == 0
st = collections.Counter()
for n in range(N):
    gens = np.zeros(nb, bool)
    for _ in range(rng.integers(1, 5)): gens[rng.integers(1, nb)] = True
    F = upclose(gens); pi1 = rng.permutation(m); pi2 = rng.permutation(m); F = shiftclose(F, pi1)
    blocker = np.array([not any(F[j] and not (B[k] & B[j]).any() for j in range(nb)) for k in range(nb)])
    G = blocker.copy()
    if rng.random() < 0.6:
        H = upclose(np.eye(nb, dtype=bool)[rng.integers(1, nb)] | np.eye(nb, dtype=bool)[rng.integers(1, nb)]); G = G & H
    G = largest_shifted_inside(G, pi2)
    if not F.any() or not G.any() or F[0] or G[0]: continue
    for s in np.where(~F)[0]:
        S = B[s]
        if not all(F[idx(S | (np.arange(m) == i))] for i in range(m) if not S[i]): continue
        T = ~S
        if not G[idx(T)]: continue
        for tp in np.where(~G)[0]:
            Tp = B[tp]
            if not all(G[idx(Tp | (np.arange(m) == i))] for i in range(m) if not Tp[i]): continue
            Sp = ~Tp
            if not F[idx(Sp)]: continue
            rows = [-(B[u].astype(float) - Sp) for u in np.where(F)[0]] + [-(B[g].astype(float) - T) for g in np.where(G)[0]] + [-(Sp.astype(float) - S)]
            rs = linprog(np.zeros(m), A_ub=np.array(rows), b_ub=np.zeros(len(rows)), A_eq=np.ones((1, m)), b_eq=[1], bounds=[(0, None)] * m, method='highs')
            if rs.status == 0: continue
            st['fail'] += 1
            st[('G up', is_up(G))] += 1; st[('G shifted', is_shifted(G, pi2))] += 1; st[('F shifted', is_shifted(F, pi1))] += 1
            wf = weighted_top(F, s); wg = weighted_top(G, tp); st[('F weighted, S top', wf)] += 1; st[('G weighted, T\' top', wg)] += 1; st[('both weighted', wf and wg)] += 1
print(dict(st))

def weighted_any(Fm):
    rows = []; rhs = []
    for k in range(nb):
        x = np.r_[B[k].astype(float), -1.0]
        if Fm[k]: rows.append(-x); rhs.append(-1)
        else: rows.append(x); rhs.append(0)
    rs = linprog(np.zeros(m + 1), A_ub=np.array(rows), b_ub=np.array(rhs, float), bounds=[(1e-3, None)] * m + [(None, None)], method='highs')
    return rs.status == 0
# rerun the failing cases and report G's structure
rng = np.random.default_rng(2); cnt = 0
for n in range(400):
    gens = np.zeros(nb, bool)
    for _ in range(rng.integers(1, 5)): gens[rng.integers(1, nb)] = True
    F = upclose(gens); pi1 = rng.permutation(m); pi2 = rng.permutation(m); F = shiftclose(F, pi1)
    blocker = np.array([not any(F[j] and not (B[k] & B[j]).any() for j in range(nb)) for k in range(nb)])
    G = blocker.copy()
    if rng.random() < 0.6:
        H = upclose(np.eye(nb, dtype=bool)[rng.integers(1, nb)] | np.eye(nb, dtype=bool)[rng.integers(1, nb)]); G = G & H
    G = largest_shifted_inside(G, pi2)
    if not F.any() or not G.any() or F[0] or G[0]: continue
    for s in np.where(~F)[0]:
        S = B[s]
        if not all(F[idx(S | (np.arange(m) == i))] for i in range(m) if not S[i]): continue
        T = ~S
        if not G[idx(T)]: continue
        for tp in np.where(~G)[0]:
            Tp = B[tp]
            if not all(G[idx(Tp | (np.arange(m) == i))] for i in range(m) if not Tp[i]): continue
            Sp = ~Tp
            if not F[idx(Sp)]: continue
            rows = [-(B[u].astype(float) - Sp) for u in np.where(F)[0]] + [-(B[g].astype(float) - T) for g in np.where(G)[0]] + [-(Sp.astype(float) - S)]
            rs = linprog(np.zeros(m), A_ub=np.array(rows), b_ub=np.zeros(len(rows)), A_eq=np.ones((1, m)), b_eq=[1], bounds=[(0, None)] * m, method='highs')
            if rs.status == 0: continue
            print('FAIL: S', np.where(S)[0].tolist(), "S'", np.where(Sp)[0].tolist(), 'G weighted (any threshold):', weighted_any(G), 'F weighted:', weighted_any(F))
            print('   G minimal sets:', [np.where(B[k])[0].tolist() for k in np.where(G)[0] if not any(G[idx(B[k] & ~(np.arange(m) == i))] for i in np.where(B[k])[0])])
            print('   F minimal sets:', [np.where(B[k])[0].tolist() for k in np.where(F)[0] if not any(F[idx(B[k] & ~(np.arange(m) == i))] for i in np.where(B[k])[0])])
