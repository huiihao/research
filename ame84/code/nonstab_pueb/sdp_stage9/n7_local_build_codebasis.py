"""Rebuild the n=7 local transforms in the CODE's Q basis (n7_setup.pkl Qs).

Same construction as n7_local_build.py, but Q for partition part of local
block alpha is taken from Qs[(alpha,part)] of n7_setup.pkl, so that the
resulting block coordinates agree with the code's compress() convention
used to build the R1/W1 constraint rows and the direct orbit_blocks.

Saves n7_local_R{alpha}_c{c}.npz (overwriting the dense-SVD version; the
block list/permutation structure is unchanged) with metadata parts, sizes,
offsets, mults, n.
"""
import numpy as np, itertools, time, pickle
from itertools import combinations_with_replacement
with open('n7_setup.pkl','rb') as f: SET=pickle.load(f)
Qs=SET['Qs']; NN=SET['nn']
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
    for p in plist: assert (alpha,p) in Qs, (alpha,p)
    sizes={p:Qs[(alpha,p)].shape[1] for p in plist}
    d=sum(sizes[p]**2 for p in plist)
    mults=list(combinations_with_replacement(range(n*n),c)); midx={m:i for i,m in enumerate(mults)}
    assert d==len(mults),(alpha,c,d,len(mults))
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
            Q=Qs[(alpha,p)]; s=sizes[p]
            R[roff[p]:roff[p]+s*s,mu]+=np.outer(np.conj(Q[I,:]),Q[J,:]).ravel()
        if cnt and cnt%500000==0:
            print('  alpha %d c %d seq %d t=%.0f'%(alpha,c,cnt,time.time()-t0),flush=True)
    np.savez('n7_local_R%d_c%d.npz'%(alpha,c),R=R,mults=np.array(mults),
             parts=np.array(plist,dtype=object),sizes=np.array([sizes[p] for p in plist]),
             offsets=np.array([roff[p] for p in plist]),n=n)
    np.save('n7_local_R%d_c%d_inv.npy'%(alpha,c),np.linalg.inv(R) if R.shape[0]>1 else np.ones_like(R))
    print('saved code-basis R%d_c%d shape %s t=%.0f'%(alpha,c,R.shape,time.time()-t0),flush=True)
for c in range(8): build(0,3,c)
for c in range(8): build(1,2,c)
print('all code-basis local transforms built')
