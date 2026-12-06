"""Round 35: annealing hunt against coupled two-price families for one-good moves (case I skipped).
Score per move = length of the family's feasible agent-1 share interval if feasible, else -(least uniform relaxation).
Modes: G1 (p=q on S), G2 (p=q on T'), S0 (G1 and q_x=0), T0 (G2 and p_x=0), full."""
import numpy as np, sys, time
from scipy.optimize import linprog
from po import setup, pareto
mode, m, secs, seed = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]); rng = np.random.default_rng(seed)
RM = 1e3
def build(B, u1, u2, kA, kB, couple, zz):
    nb = len(B); n = 2 * m + 2; Rr = 2 * m; E = 2 * m + 1; A_ = []; b_ = []
    for off, k in ((0, kA), (m, kB)):
        S = B[k]; T = 1 - S; F = B[u1 > u1[k] + 1e-12]; G = B[u2 > u2[nb - 1 - k] + 1e-12]
        r = np.zeros(n); r[off:off + m] = S; r[Rr] = -1; A_.append(r); b_.append(0)
        r = np.zeros(n); r[off:off + m] = T; A_.append(r); b_.append(1)
        for U in F: r = np.zeros(n); r[off:off + m] = -U; r[Rr] = 1; r[E] = -1; A_.append(r); b_.append(0)
        for W in G: r = np.zeros(n); r[off:off + m] = -W; r[E] = -1; A_.append(r); b_.append(-1)
    Aeq = []
    for j in couple: r = np.zeros(n); r[j] = 1; r[m + j] = -1; Aeq.append(r)
    for j in zz: r = np.zeros(n); r[j] = 1; Aeq.append(r)
    return np.array(A_), np.array(b_, float), (np.array(Aeq) if Aeq else None), (np.zeros(len(Aeq)) if Aeq else None), n, Rr, E
def fam_score(B, u1, u2, kA, kB, couple, zz):
    A_, b_, Ae, be, n, Rr, E = build(B, u1, u2, kA, kB, couple, zz)
    bnd = [(0, None)] * (2 * m) + [(0, RM), (0, None)]
    c = np.zeros(n); c[E] = 1
    r0 = linprog(c, A_ub=A_, b_ub=b_, A_eq=Ae, b_eq=be, bounds=bnd, method='highs')
    if r0.fun > 1e-9: return -r0.fun
    bnd[E] = (0, 0); out = []
    for sg in (1, -1):
        c = np.zeros(n); c[Rr] = sg; r = linprog(c, A_ub=A_, b_ub=b_, A_eq=Ae, b_eq=be, bounds=bnd, method='highs'); out.append(r.x[Rr])
    sh = lambda R: R / (1 + R)
    return sh(out[1]) - sh(out[0])
def score(v1, v2):
    _, v1, v2, B, u1, u2 = setup(v1, v2)
    if len(set(np.round(u1, 10))) < len(u1) or len(set(np.round(u2, 10))) < len(u2): return 9, None
    P = pareto(u1, u2); best = 9; arg = None
    for kA, kB in zip(P, P[1:]):
        S, Sp = B[kA], B[kB]
        if S.sum() == 0 or Sp.sum() == m or (S * (1 - Sp)).sum() > 0: continue
        if u1[kA] < .5 < u2[kB]: continue
        x = int(np.nonzero(Sp - S)[0][0]); Sj = [j for j in range(m) if S[j]]; Tj = [j for j in range(m) if not Sp[j]]
        cp, zz = {'G1': (Sj, []), 'G2': (Tj, []), 'S0': (Sj, [m + x]), 'T0': (Tj, [x]), 'full': ([], [])}[mode]
        e = fam_score(B, u1, u2, kA, kB, cp, zz)
        if e < best: best, arg = e, (Sj, x)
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
    for step in range(120):
        n1 = v1 * np.exp(.05 * rng.standard_normal(m) * (rng.random(m) < .4)); n2 = v2 * np.exp(.05 * rng.standard_normal(m) * (rng.random(m) < .4))
        sc, ar = score(n1, n2)
        if sc < cur or rng.random() < np.exp(-(sc - cur) / T): v1, v2, cur, arg = n1, n2, sc, ar
        T *= .97
        if cur < glob:
            glob = cur; print(f'{time.time()-t0:.0f}s min {glob:.6f}', arg, flush=True)
            if glob < -1e-7: print('FAIL', mode, arg, (v1 / v1.sum()).tolist(), (v2 / v2.sum()).tolist(), flush=True)
print('done', mode, m, glob)
