import numpy as np, pickle, sys
from fractions import Fraction as Fr
from scipy.optimize import linprog
from po import setup, pareto, lp_interval
def cert(S, T, Fs, Gs, b, kind):
    nF, nG = len(Fs), len(Gs); n = nF + nG + 2; mm = len(S)
    A_ub = np.hstack([Fs.T, Gs.T, -S[:, None], -T[:, None]]); A_eq = np.r_[np.full(nF, b), np.full(nG, 1 - b), -b, -(1 - b)][None]
    c = np.r_[np.zeros(nF), -np.ones(nG), -1, 1] if kind == 'A' else np.r_[-np.ones(nF), np.zeros(nG), 1, -1]
    return linprog(c, A_ub=A_ub, b_ub=np.zeros(mm), A_eq=A_eq, b_eq=[1], bounds=[(0, None)] * n, method='highs')
