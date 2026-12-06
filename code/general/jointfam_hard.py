import numpy as np, pickle
from po import setup, pareto
from jointfam import joint
mk = {'cand9': ([535600, 422862, 870019, 794428, 649217, 2171, 366685, 432237, 415893], [832729, 632585, 775100, 373071, 41501, 816221, 923667, 632150, 600542]),
      'xfree': ([100618, 69487, 203131, 149114, 191777, 285873], [166201, 144330, 96748, 143700, 233887, 215135]),
      'dfail': ([64622, 184289, 161865, 151412, 64614, 373198], [70380, 214698, 117096, 160514, 75619, 361692])}
for nm, (a, b) in mk.items():
    m, v1, v2, B, u1, u2 = setup(np.array(a, float), np.array(b, float)); po = pareto(u1, u2)
    for kA, kB in zip(po, po[1:]):
        S, Sp = B[kA], B[kB]
        if not (np.all(S <= Sp) and Sp.sum() == S.sum() + 1) or Sp.sum() == m or S.sum() == 0: continue
        Sj = [j for j in range(m) if S[j]]; Tpj = [j for j in range(m) if not Sp[j]]
        print(nm, Sj, int(np.where(Sp - S)[0][0]), 'full', joint(B, u1, u2, kA, kB, []), 'shared', joint(B, u1, u2, kA, kB, list(range(m))),
              'G1', joint(B, u1, u2, kA, kB, Sj), 'G2', joint(B, u1, u2, kA, kB, Tpj))
