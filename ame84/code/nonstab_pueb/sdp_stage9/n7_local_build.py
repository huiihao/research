"""Build the n=7 local Schur-Weyl transforms R_alpha(c), alpha=0,1, c=0..7.

For a local block alpha (matrix size n_alpha = 3 for alpha=0, 2 for alpha=1),
R_alpha(c) maps the raw-sum coefficients of c local matrix units to the
Wedderburn block coordinates:
  rows: for every partition part of c with <= n_alpha parts, the raveled
        s_part x s_part matrix Q_part^dag (sum over distinct orderings of
        the unit product) Q_part, concatenated in parts order;
  cols: combinations_with_replacement of the n_alpha^2 unit types, length c.

Built by summing over all ordered unit sequences (each contributes the outer
product conj(Q[I,:]) (x) Q[J,:] to its multiset column).  Total work
~ n_alpha^(2c) * sum_part s_part^2.

Saves n7_local_R{alpha}_c{c}.npz with R, mults, parts, sizes, offsets.
"""
import numpy as np, itertools, time
from itertools import combinations_with_replacement
src=open('n4_blocks_test.py').read()
cut=src.index('tests=[(0,0,0,0)')
exec(src[:cut])
def parts_list(m,maxpart=None):
    if maxpart is None: maxpart=m
    if m==0: return [()]
    out=[]
    for k in range(min(m,maxpart),0,-1):
        for r in parts_list(m-k,k): out.append((k,)+r)
    return out
def build(alpha,n,c):
    units=[(i,j) for i in range(n) for j in range(n)]
    plist=[p for p in parts_list(c) if len(p)<=n]
    Qs={p:young_basis(p,n) for p in plist}; sizes={p:Qs[p].shape[1] for p in plist}
    d=sum(sizes[p]**2 for p in plist)
    mults=list(combinations_with_replacement(range(n*n),c)); midx={m:i for i,m in enumerate(mults)}
    assert d==len(mults)
    R=np.zeros((d,len(mults)),dtype=complex)
    roff={}; o=0
    for p in plist: roff[p]=o; o+=sizes[p]**2
    t0=time.time()
    for cnt,seq in enumerate(itertools.product(range(n*n),repeat=c)):
        Is=tuple(units[u][0] for u in seq); Js=tuple(units[u][1] for u in seq)
        I=0; J=0
        for x in Is: I=I*n+x
        for x in Js: J=J*n+x
        mu=midx[tuple(sorted(seq))]
        for p in plist:
            Q=Qs[p]; s=sizes[p]
            R[roff[p]:roff[p]+s*s,mu]+=np.outer(np.conj(Q[I,:]),Q[J,:]).ravel()
        if cnt and cnt%500000==0:
            print('  alpha %d c %d seq %d t=%.0f'%(alpha,c,cnt,time.time()-t0),flush=True)
    np.savez('n7_local_R%d_c%d.npz'%(alpha,c),R=R,mults=np.array(mults),
             parts=np.array(plist,dtype=object),sizes=np.array([sizes[p] for p in plist]),
             offsets=np.array([roff[p] for p in plist]),n=n)
    cond=np.linalg.cond(R) if R.shape[0]<=1500 else float('nan')
    print('saved R%d_c%d: shape %s cond %.2e t=%.0f'%(alpha,c,R.shape,cond,time.time()-t0),flush=True)
for c in range(8):
    build(0,3,c)
for c in range(8):
    build(1,2,c)
print('all local transforms built')
