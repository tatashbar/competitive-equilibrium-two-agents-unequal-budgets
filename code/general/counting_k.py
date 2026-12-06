"""Round 31: counting prices. Price 1 on a set K, 0 elsewhere. Split (S,T) is a weak CE at agent-1 share k1/(k1+k2)
(k1 = |S&K|, k2 = |T&K|) iff v1(M-K) + top_{k1-1} v1(K) <= v1(S) and v2(M-K) + top_{k2-1} v2(K) <= v2(T)
(top_{-1} := -inf, i.e. k=0 imposes nothing). Test: explicit value points + counting points settle every one-good move?"""
import numpy as np, sys, itertools, collections
from po import setup, pareto, lp_interval
m, Nit, seed = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed); c = collections.Counter()
sh = lambda r: r / (1 + r)
def top(v, K, j):
    if j < 0: return -np.inf
    return np.sort(v[K])[::-1][:j].sum()
def counting_shares(v1, v2, S):
    T = 1 - S; out = []
    for mask in range(1, 1 << m):
        K = np.array([(mask >> i) & 1 for i in range(m)], bool); k1 = int((S.astype(bool) & K).sum()); k2 = int((T.astype(bool) & K).sum())
        if v1[~K].sum() + top(v1, K, k1 - 1) <= v1 @ S + 1e-12 and v2[~K].sum() + top(v2, K, k2 - 1) <= v2 @ T + 1e-12:
            out.append((k1 / (k1 + k2), mask))
    return out
for it in range(Nit):
    v1 = rng.random(m) ** rng.choice([1, 2, 3, 4]); v2 = rng.random(m) ** rng.choice([1, 2, 3, 4])
    if it % 2: base = rng.choice([1, 1, .3, .05], m); v1 = base * (1 + .1 * rng.standard_normal(m)) ** 2; v2 = rng.permutation(base) * (1 + .1 * rng.standard_normal(m)) ** 2
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 12))) < len(u1) or len(set(np.round(u2, 12))) < len(u2): continue
    P = pareto(u1, u2)
    for i in range(len(P) - 1):
        k, k2 = P[i], P[i + 1]; S, Sp = B[k], B[k2]; a, s, ap, sp = u1[k], u2[k], u1[k2], u2[k2]
        if S.sum() == 0 or Sp.sum() == m or (S * (1 - Sp)).sum() > 0: continue
        c['moves'] += 1; w2 = sp - s
        Ap = [a, s, sp / (1 + sp - s), s / (1 - w2)]; Bp = [ap, sp, ap / (1 + ap - a), a / (1 + a - ap)]
        if max(Ap) >= min(Bp) - 1e-12: continue
        c['value fail'] += 1
        cA = counting_shares(v1, v2, S); cB = counting_shares(v1, v2, Sp)
        IA = lp_interval(B, u1, u2, k); IB = lp_interval(B, u1, u2, k2); hiA, loB = sh(IA[1]), sh(IB[0])
        for x_, _ in cA: assert x_ <= hiA + 1e-6
        for x_, _ in cB: assert x_ >= loB - 1e-6
        ok = max(Ap + [t for t, _ in cA]) >= min(Bp + [t for t, _ in cB]) - 1e-12; c['counting rescues'] += ok
        need = [];
        if cA: tA, mA = max(cA); 
        if cB: tB, mB = min(cB)
        def kind(mask):
            K = np.array([(mask >> i) & 1 for i in range(m)], bool); r = []
            for nm, w in (('v1', v1), ('v2', v2), ('sum', v1 + v2), ('min', np.minimum(v1, v2))):
                if (not (~K).any()) or w[K].min() > w[~K].max() - 1e-12: r.append(nm)
            return r
        if cA and tA > max(Ap): c['A K upper ' + ','.join(kind(mA))] += 1
        if cB and tB < min(Bp): c['B K upper ' + ','.join(kind(mB))] += 1
        if not ok: print('  still open: hiA', round(hiA, 4), 'loB', round(loB, 4), 'S', np.nonzero(S)[0].tolist(), 'Sp', np.nonzero(Sp)[0].tolist(), np.round(v1, 3).tolist(), np.round(v2, 3).tolist(), flush=True)
print('m', m, dict(c))
