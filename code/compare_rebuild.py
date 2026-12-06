"""Compare the tables rebuilt from scratch with the tables saved with the draft.
Usage: python compare_rebuild.py <folder with the saved .pkl files> <folder with the rebuilt .pkl files>
Reads Python pickles written by the paper's own programs (orders.py, upsets.py, exhaust.py)."""
import pickle
import sys

import numpy as np

A, B = sys.argv[1], sys.argv[2]
for m in (4, 5):
    Ba, supa, laba = pickle.load(open(f"{A}/up{m}.pkl", "rb"))
    Bb, supb, labb = pickle.load(open(f"{B}/up{m}.pkl", "rb"))
    same_B = np.array_equal(Ba, Bb)
    sa, sb = {tuple(r) for r in supa}, {tuple(r) for r in supb}
    la, lb = {tuple(r) for r in laba}, {tuple(r) for r in labb}
    print(f"m={m}: bundle layout equal {same_B}; sorted orders saved {len(sa)}, rebuilt {len(sb)}, equal as sets {sa == sb};"
          f" labelled orders saved {len(la)}, rebuilt {len(lb)}, equal as sets {la == lb}")
    (ra,) = pickle.load(open(f"{A}/tables{m}.pkl", "rb"))
    (rb,) = pickle.load(open(f"{B}/tables{m}.pkl", "rb"))
    n = bad = nonempty = 0
    worst = 0.0
    for (ka, u1a, u2a, ta), (kb, u1b, u2b, tb) in zip(ra, rb):
        assert ka == kb and list(u1a) == list(u1b) and list(u2a) == list(u2b), "table keys differ"
        fa, fb = np.isfinite(ta[..., 0]), np.isfinite(tb[..., 0])
        n += fa.size
        nonempty += int(fa.sum())
        if not np.array_equal(fa, fb):
            bad += int((fa != fb).sum())
            continue
        d = np.abs(np.minimum(ta[fa], 1e6) - np.minimum(tb[fb], 1e6))
        worst = max(worst, float(d.max()) if d.size else 0.0)
        bad += int((d > 1e-6).sum())
    print(f"m={m}: interval programs {n}, nonempty in the saved tables {nonempty}, entries that differ {bad},"
          f" largest difference of an end {worst:.2e}")
