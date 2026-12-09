"""n=4 validation of the DUAL (Farkas) approach to the Gamma relaxation.

The primal relaxation variables are the orbit coefficients c_j of the
G-invariant Gamma = sum_j c_j E_j.  The linear constraints are rows L_i . c = b_i
(~80 rows).  Infeasibility is certified by y with b.y > 0 and
    M(y) = sum_i y_i sum_j (L_i[j]/|orbit_j|) E_j  <= 0  (as an operator).
M_i := sum_j (L_i[j]/|orbit_j|) E_j is the group average of a PRODUCT element;
its Wedderburn blocks are computable site-by-site:
  avg_G (x) M_s = (1/|S_4|) sum_{pi in S_4} (x)_s M(type_{pi(s)}),
  M(v) = sum_t (N_t(v)/|orbit_t|) L_t,  N_t(v) = #{b: type(v,b)=t}.
This script checks the product formula against the direct orbital sum for the
C1/C2 constraints of selected letter orbits at n=4.
"""
import numpy as np, itertools, time
from math import factorial
from functools import lru_cache
t0=time.time()
src=open('n4_blocks_test.py').read()
cut=src.index('tests=[(0,0,0,0)')
exec(src[:cut])
n_total=4
# ---- letter orbits (as in n4_sdp_constraints) ----
vrep={'z':(0,0),'h':(2,0),'p':(1,0)}
vsize={'z':1,'h':3,'p':12}
letter_orbits=[]
for combo in itertools.combinations_with_replacement('zhp',4):
    cnt={c:combo.count(c) for c in 'zhp'}
    size=factorial(4)
    for c in 'zhp': size//=factorial(cnt[c])
    for c in 'zhp': size*=vsize[c]**(cnt[c])
    labs=[vrep[c] for c in combo]
    letter_orbits.append((combo,size,tuple(labs)))
osz=np.array([len(o) for o in lorbits])
li={l:i for i,l in enumerate(labels)}
tp_loc=np.zeros((16,16),dtype=int)
for ia,la in enumerate(labels):
    for ib,lb in enumerate(labels): tp_loc[ia,ib]=ltype[(la,lb)]
Mcoef={}; Dcoef={}
for c,v in vrep.items():
    cnt=np.zeros(16)
    for ib in range(16): cnt[tp_loc[li[v],ib]]+=1.0
    Mcoef[c]=cnt/osz
    dv=tp_loc[li[v],li[v]]
    Dcoef[c]=np.eye(16)[dv]/osz[dv]
print('N_t(z):',np.round(Mcoef['z']*osz,3))
print('N_t(h):',np.round(Mcoef['h']*osz,3))
print('N_t(p):',np.round(Mcoef['p']*osz,3))
# ---- block machinery ----
binfo=[]
for counts,parts,mval,dval in blocks:
    cls=site_class(counts)
    sites_by_class=[[s for s in range(n_total) if cls[s]==a] for a in range(5)]
    binfo.append((sites_by_class,parts,mval,dval))
@lru_cache(None)
def Qcache(alpha,part):
    return young_basis(part,nn[alpha])
def local_block(alpha,coef):
    if alpha==0: return np.tensordot(coef,B0,axes=(0,0))
    if alpha==1: return np.tensordot(coef,B1,axes=(0,0))
    return np.array([[np.dot(coef,lam[alpha-2])]],dtype=complex)
def compress(alpha,part,coefs):
    Q=Qcache(alpha,part)
    M=np.ones((1,1),dtype=complex)
    for cf in coefs: M=np.kron(M,local_block(alpha,cf))
    return Q.conj().T@M@Q
def element_blocks(coefs_per_site,denom):
    acc=[None]*len(blocks)
    for perm in itertools.permutations(range(n_total)):
        for bi,(sites_by_class,parts,mval,dval) in enumerate(binfo):
            Y=None
            for a in range(5):
                sites=sites_by_class[a]
                if not sites: continue
                Xa=compress(a,parts[a],[coefs_per_site[perm[s]] for s in sites])
                Y=Xa if Y is None else np.kron(Y,Xa)
            acc[bi]=Y if acc[bi] is None else acc[bi]+Y
    return [A/denom for A in acc]
mults=list(itertools.combinations_with_replacement(range(16),n_total))
idx_mult={m:i for i,m in enumerate(mults)}
osz_loc=osz
def orbit_size(mult):
    from collections import Counter
    cnt=Counter(mult); p=factorial(n_total)
    for c in cnt.values(): p//=factorial(c)
    for t in mult: p*=osz_loc[t]
    return p
def orbit_blocks(j):
    mult=mults[j]; perms=list(distinct_perms(mult))
    out=[]
    for bi,(sites_by_class,parts,mval,dval) in enumerate(binfo):
        s=None
        for perm in perms:
            Y=None
            for a in range(5):
                sites=sites_by_class[a]
                if not sites: continue
                Xa=class_op(a,parts[a],tuple(perm[s2] for s2 in sites))
                Y=Xa if Y is None else np.kron(Y,Xa)
            s=Y if s is None else s+Y
        out.append(s)
    return out
def direct_blocks(Lrow):
    acc=[np.zeros((mval,mval),dtype=complex) for counts,parts,mval,dval in blocks]
    nz=[j for j in range(len(Lrow)) if abs(Lrow[j])>1e-14]
    for j in nz:
        w=Lrow[j]/orbit_size(mults[j])
        X=orbit_blocks(j)
        for bi in range(len(blocks)): acc[bi]+=w*X[bi]
    return acc,nz
# ---- C1/C2 rows ----
Norb=len(mults)
def row_pair(labs,bidx=None):
    if bidx is None:
        ts=tuple(sorted(tp_loc[li[labs[s]],li[labs[s]]] for s in range(n_total)))
    else:
        ts=tuple(sorted(tp_loc[li[labs[s]],bidx[s]] for s in range(n_total)))
    return idx_mult[ts]
tests=('pppp','hhhp')
for combo,size,labs in letter_orbits:
    if ''.join(combo) not in tests: continue
    print('==== combo',''.join(combo),'size',size,flush=True)
    types=list(combo)
    # C1 element: avg(|a><0|) - avg(|a><a|)
    coefA=[np.eye(16)[tp_loc[li[vrep[c]],0]]/osz[tp_loc[li[vrep[c]],0]] for c in types]
    coefD=[Dcoef[c] for c in types]
    blocks_prod=[A-D for A,D in zip(element_blocks(coefA,24),element_blocks(coefD,24))]
    L=np.zeros(Norb); L[row_pair(labs,(0,0,0,0))]+=1.0; L[row_pair(labs,None)]-=1.0
    blocks_dir,nz=direct_blocks(L)
    err=max(np.linalg.norm(blocks_prod[i]-blocks_dir[i]) for i in range(len(blocks)))
    scale=max(np.linalg.norm(blocks_dir[i]) for i in range(len(blocks)))
    print('  C1 product-vs-direct max abs err %.3e  (scale %.3e, support %d, t=%.0f s)'%(err,scale,len(nz),time.time()-t0),flush=True)
    # C2 element: avg(sum_b |a><b|) - 256 avg(|a><a|)
    blocks_prod=[A-256.0*D for A,D in zip(element_blocks([Mcoef[c] for c in types],24),element_blocks(coefD,24))]
    L2=np.zeros(Norb)
    for b in itertools.product(range(16),repeat=n_total):
        L2[row_pair(labs,b)]+=1.0
    L2[row_pair(labs,None)]-=256.0
    blocks_dir2,nz2=direct_blocks(L2)
    err2=max(np.linalg.norm(blocks_prod[i]-blocks_dir2[i]) for i in range(len(blocks)))
    scale2=max(np.linalg.norm(blocks_dir2[i]) for i in range(len(blocks)))
    print('  C2 product-vs-direct max abs err %.3e  (scale %.3e, support %d, t=%.0f s)'%(err2,scale2,len(nz2),time.time()-t0),flush=True)
print('done')
