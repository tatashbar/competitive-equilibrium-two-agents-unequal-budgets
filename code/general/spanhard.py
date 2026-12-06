import numpy as np, pickle, sys
from spanprice_lib import rng_span
from po import setup
for f in sys.argv[1:]:
    for h in pickle.load(open(f, 'rb')):
        _, v1, v2, B, u1, u2 = setup(h['v1'], h['v2'])
        kA = int(np.where((B == h['S']).all(1))[0][0]); kB = int(np.where((B == h['Sp']).all(1))[0][0])
        print(f, 'full', round(h['hiA'], 4), round(h['loB'], 4), 'restricted A', np.round(rng_span(B, v1, v2, u1, u2, kA), 4), 'B', np.round(rng_span(B, v1, v2, u1, u2, kB), 4))
