"""Index idea: at a generic budget ratio r, how many Pareto-optimal splits are CE? Is the count always odd?"""
import numpy as np, sys
from po import setup, pareto, lp_interval
rng=np.random.default_rng(int(sys.argv[2])); m=int(sys.argv[1]); N=int(sys.argv[3])
from collections import Counter
cnt=Counter(); bad=[]
for it in range(N):
    if rng.random()<0.5: v1=rng.random(m); v2=rng.random(m)
    else:
        base=rng.random(m); v1=base*np.exp(0.3*rng.standard_normal(m)); v2=base*np.exp(0.3*rng.standard_normal(m))
    mm,v1,v2,B,u1,u2=setup(v1,v2); po=pareto(u1,u2)
    ivs=[]
    for k in po:
        I=lp_interval(B,u1,u2,k)
        if I is not None: ivs.append(I)
    ends=sorted(set([e for I in ivs for e in I if 1e-9<e<1e5]))
    pts=[ (ends[i]+ends[i+1])/2 for i in range(len(ends)-1)]+[ends[0]/2, ends[-1]*2] if ends else [1.0]
    for r in pts:
        c=sum(1 for lo,hi in ivs if lo+1e-9<r<hi-1e-9)
        cnt[c]+=1
        if c%2==0: bad.append((it,r,c))
        if c==0: print("ZERO",it,r,[e for e in ends if abs(e-r)<1e-3])
print(m,dict(cnt),len(bad))
