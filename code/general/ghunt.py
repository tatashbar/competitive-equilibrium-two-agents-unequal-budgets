"""Round 35: annealing hunt against the half-shared price conjectures for one-good moves A=(S,T), B=(S+x,T-x).
mode G1: A's and B's prices agree on S.  mode G2: they agree on T' = T - x.  mode full: no coupling (the real overlap).
Score = min over one-good moves of eps*, the largest common margin on all 'preferred bundle costs >= budget' rows.
eps* < 0 means the family fails for that move."""
import numpy as np, sys, time
from scipy.optimize import linprog
from po import setup, pareto
mode, m, secs, seed = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]); rng = np.random.default_rng(seed)
def eps_star(B, u1, u2, kA, kB, couple, zz=()):
    nb = len(B); n = 2 * m + 2; Rr = 2 * m; E = 2 * m + 1; A_ = []; b_ = []
    for off, k in ((0, kA), (m, kB)):
        S = B[k]; T = 1 - S; F = B[u1 > u1[k] + 1e-12]; G = B[u2 > u2[nb - 1 - k] + 1e-12]
        r = np.zeros(n); r[off:off + m] = S; r[Rr] = -1; A_.append(r); b_.append(0)
        r = np.zeros(n); r[off:off + m] = T; A_.append(r); b_.append(1)
        for U in F: r = np.zeros(n); r[off:off + m] = -U; r[Rr] = 1; r[E] = 1; A_.append(r); b_.append(0)
        for W in G: r = np.zeros(n); r[off:off + m] = -W; r[E] = 1; A_.append(r); b_.append(-1)
    Aeq = [];
    for j in couple: r = np.zeros(n); r[j] = 1; r[m + j] = -1; Aeq.append(r)
    for j in zz: r = np.zeros(n); r[j] = 1; Aeq.append(r)
    c = np.zeros(n); c[E] = -1
    res = linprog(c, A_ub=np.array(A_), b_ub=np.array(b_), A_eq=np.array(Aeq) if Aeq else None, b_eq=np.zeros(len(Aeq)) if Aeq else None,
                  bounds=[(0, None)] * (2 * m) + [(0, 1e3), (-1, 1)], method='highs')
    return res.x[E] if res.status == 0 else -1
def score(v1, v2):
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 10))) < len(u1) or len(set(np.round(u2, 10))) < len(u2): return 9, None
    P = pareto(u1, u2); best = 9; arg = None
    for kA, kB in zip(P, P[1:]):
        S, Sp = B[kA], B[kB]
        if S.sum() == 0 or Sp.sum() == m or (S * (1 - Sp)).sum() > 0: continue
        if u1[kA] < .5 < u2[kB]: continue          # case I touches at 1/2 (proved): skip
        x = int(np.nonzero(Sp - S)[0][0]); Sj = [j for j in range(m) if S[j]]; Tj = [j for j in range(m) if not Sp[j]]
        cp, zz = {'G1': (Sj, []), 'G2': (Tj, []), 'S0': (Sj, [m + x]), 'T0': (Tj, [x]), 'full': ([], [])}[mode]
        e = eps_star(B, u1, u2, kA, kB, cp, zz)
        if e < best: best, arg = e, (np.nonzero(S)[0].tolist(), int(np.nonzero(Sp - S)[0][0]))
    return best, arg
def fresh():
    kind = rng.integers(3)
    if kind == 0: base = rng.choice([1, 1, 1, .3, .05], m)
    elif kind == 1: base = rng.random(m) ** 3
    else: base = np.round(rng.random(m) * 4) / 4 + .05
    return base * (1 + .08 * rng.standard_normal(m)) ** 2 + 1e-4, rng.permutation(base) * (1 + .08 * rng.standard_normal(m)) ** 2 + 1e-4
t0 = time.time(); glob = 9
while time.time() - t0 < secs:
    v1, v2 = fresh(); cur, arg = score(v1, v2)
    if cur > 5: continue
    T = .01
    for step in range(150):
        n1 = v1 * np.exp(.05 * rng.standard_normal(m) * (rng.random(m) < .4)); n2 = v2 * np.exp(.05 * rng.standard_normal(m) * (rng.random(m) < .4))
        sc, ar = score(n1, n2)
        if sc < cur or rng.random() < np.exp(-(sc - cur) / T): v1, v2, cur, arg = n1, n2, sc, ar
        T *= .97
        if cur < glob:
            glob = cur; print(f'{time.time()-t0:.0f}s min {glob:.6f}', arg, flush=True)
            if glob < -1e-7: print('FAIL', mode, arg, (v1 / v1.sum()).tolist(), (v2 / v2.sum()).tolist(), flush=True)
print('done', mode, m, glob)
