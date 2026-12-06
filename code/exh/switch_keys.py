"""Exhaustive switching lemma, 5 goods: collect every distinct (F, S, S', G) arising from consecutive frontier splits
over all 516 sorted x 61,920 labeled additive orders. F = agent 1's bundles above S; G = agent 2's bundles above M\\S'."""
import numpy as np, pickle, time
m = 5; B, sup, lab = pickle.load(open('up5.pkl', 'rb')); nb = len(B)
def popcount(a):
    a = a.astype(np.int64); c = np.zeros(a.shape, np.int64)
    for b in range(nb): c += (a >> b) & 1
    return c
rank1 = popcount(sup); rank2 = popcount(lab)
t0 = time.time(); keys = []; npairs = 0; nl = len(lab)
for i in range(len(sup)):
    o = np.argsort(rank1[i]); comp = rank2[:, nb - 1 - o]
    best = np.full(nl, 10**9); po = np.zeros(comp.shape, bool)
    for t in range(nb):
        po[:, t] = comp[:, t] < best; best = np.minimum(best, comp[:, t])
    po = po[:, ::-1]; oo = o[::-1]                      # columns in increasing agent-1 value
    nxt = np.full((nl, nb), nb); cur = np.full(nl, nb)
    for t in range(nb - 1, -1, -1):
        nxt[:, t] = cur; cur = np.where(po[:, t], t, cur)
    for t in range(nb):
        sel = po[:, t] & (nxt[:, t] < nb)
        if not sel.any(): continue
        js = np.nonzero(sel)[0]; kb = oo[nxt[js, t]]; ka = oo[t]
        G = lab[js, nb - 1 - kb]; F = np.full(len(js), sup[i, ka])
        keys.append(np.unique(np.stack([F, np.full(len(js), ka), kb, G], 1), axis=0)); npairs += len(js)
    if i % 100 == 0:
        keys = [np.unique(np.concatenate(keys), axis=0)]; print(i, len(keys[0]), round(time.time() - t0), flush=True)
U = np.unique(np.concatenate(keys), axis=0)
print('consecutive pairs', npairs, 'distinct (F, S, S\', G)', len(U), round(time.time() - t0), flush=True)
pickle.dump(U, open('switch_keys5.pkl', 'wb'))
