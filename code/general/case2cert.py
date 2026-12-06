import numpy as np, pickle, sys
from fractions import Fraction as Fr
from scipy.optimize import linprog
from po import setup, pareto, lp_interval
def cert(S, T, Fs, Gs, b, kind):
    nF, nG = len(Fs), len(Gs); n = nF + nG + 2; mm = len(S)
    A_ub = np.hstack([Fs.T, Gs.T, -S[:, None], -T[:, None]]); A_eq = np.r_[np.full(nF, b), np.full(nG, 1 - b), -b, -(1 - b)][None]
    c = np.r_[np.zeros(nF), -np.ones(nG), -1, 1] if kind == 'A' else np.r_[-np.ones(nF), np.zeros(nG), 1, -1]
    return linprog(c, A_ub=A_ub, b_ub=np.zeros(mm), A_eq=A_eq, b_eq=[1], bounds=[(0, None)] * n, method='highs')
hard = pickle.load(open(sys.argv[1], 'rb'))
for h in hard[:int(sys.argv[2])]:
    _, v1, v2, B, u1, u2 = setup(h['v1'], h['v2']); nb = len(B)
    kA = int(np.where((B == h['S']).all(1))[0][0]); kB = int(np.where((B == h['Sp']).all(1))[0][0])
    lab = lambda U: ''.join(('S' if h['S'][i] else '') + ('P' if h['Sp'][i] else '') or '-' for i in range(len(U)) if U[i])
    print(f"--- S={lab(h['S'])} S'={lab(h['Sp'])} (S=in S, P=in S') a={h['a']:.3f} s={h['s']:.3f} a'={h['ap']:.3f} s'={h['sp']:.3f} hiA={Fr(h['hiA']).limit_denominator(50)} loB={Fr(h['loB']).limit_denominator(50)}")
    for kind, k, b in (('A', kA, h['hiA'] + 1e-5), ('B', kB, h['loB'] - 1e-5)):
        S = B[k]; T = 1 - S; comp = nb - 1 - k
        Fs = B[u1 > u1[k] + 1e-12]; Gs = B[u2 > u2[comp] + 1e-12]
        x = cert(S, T, Fs, Gs, b, kind).x; nF = len(Fs)
        print(f'  {kind}: sigma={x[-2]:.3f} tau={x[-1]:.3f}')
        for j in np.where(x[:nF] > 1e-7)[0]: print(f'     agent1 {lab(Fs[j])} w={x[j]:.3f} v1={u1[np.where((B==Fs[j]).all(1))[0][0]]:.3f}')
        for j in np.where(x[nF:-2] > 1e-7)[0]: print(f'     agent2 {lab(Gs[j])} w={x[nF+j]:.3f} v2={u2[np.where((B==Gs[j]).all(1))[0][0]]:.3f}')
