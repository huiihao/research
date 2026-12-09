"""n=7 setup: block list (815 blocks), sites-by-class, and Schur module bases
Q_lambda for the local components (M3: d=3, M2: d=2, scalars: d=1).

Q bases are orthonormal bases of the image of the Young symmetrizer
c_lambda = a_lambda b_lambda on (C^d)^{otimes c}.  Single-row partitions
(the symmetric power) are built directly; other partitions use sparse
permutation operators with randomized range finding.
"""
import numpy as np, itertools, time, pickle
from math import factorial
from functools import lru_cache
import scipy.sparse as sp
t0=time.time()
def partitions(n,maxpart=None):
    if maxpart is None: maxpart=n
    if n==0: return [()]
    out=[]
    for k in range(min(n,maxpart),0,-1):
        for rest in partitions(n-k,k): out.append((k,)+rest)
    return out
@lru_cache(None)
def hook_dim(part):
    n=sum(part)
    if n==0: return 1
    dd=factorial(n)
    for i,row in enumerate(part):
        for j in range(row):
            right=row-j-1
            below=sum(1 for r in part[i+1:] if r>j)
            dd//=(right+below+1)
    return dd
@lru_cache(None)
def schur_1n(part,n):
    if sum(part)==0: return 1
    num=1; den=1
    for i,row in enumerate(part):
        for j in range(row):
            right=row-j-1
            below=sum(1 for r in part[i+1:] if r>j)
            h=right+below+1
            num*=(n+j-i); den*=h
    assert num%den==0
    return num//den
nn=[3,2,1,1,1]   # local multiplicities (block sizes)
dn=[1,2,3,3,3]   # local irrep dimensions (enter the global d_rho weights)
n_total=7
blocks=[]
def rec(alpha,counts,parts):
    if alpha==5:
        if sum(counts)!=n_total: return
        dval=factorial(n_total)
        for c in counts: dval//=factorial(c)
        mval=1
        for a in range(5):
            dval*=dn[a]**counts[a]
            dval*=hook_dim(parts[a])
            mval*=schur_1n(parts[a],nn[a])
        blocks.append((tuple(counts),tuple(parts),mval,dval))
        return
    for c in range(n_total-sum(counts)+1):
        for p in partitions(c):
            if len(p)>nn[alpha]: continue
            rec(alpha+1,counts+[c],parts+[p])
rec(0,[],[])
print('blocks',len(blocks),'sum m^2',sum(m*m for _,_,m,_ in blocks),'sum m*d',sum(m*dd for _,_,m,dd in blocks))
def site_class(counts):
    cls=[]
    for a,c in enumerate(counts): cls += [a]*c
    return cls
binfo=[]
for counts,parts,mval,dval in blocks:
    cls=site_class(counts)
    sites_by_class=[[s for s in range(n_total) if cls[s]==a] for a in range(5)]
    binfo.append((sites_by_class,parts,mval,dval))
# ---- symmetric power basis (single row) ----
def sym_Q(m,dim):
    mults=list(itertools.combinations_with_replacement(range(dim),m))
    dimt=dim**m
    idx={x:i for i,x in enumerate(itertools.product(range(dim),repeat=m))}
    Q=np.zeros((dimt,len(mults)))
    for col,mu in enumerate(mults):
        perms=set(itertools.permutations(mu))
        for p in perms: Q[idx[p],col]+=1.0/np.sqrt(len(perms))
    return Q
# ---- sparse Young machinery ----
def young_Q(lam,dim,tol=1e-8,seed=0):
    m=sum(lam)
    if m==0: return np.ones((1,1))
    if len(lam)==1: return sym_Q(m,dim)
    pos=[(i,j) for i,row in enumerate(lam) for j in range(row)]
    rowsets=[[k for k in range(m) if pos[k][0]==i] for i in range(len(lam))]
    maxcol=max(lam)
    colsets=[[k for k in range(m) if pos[k][1]==j] for j in range(maxcol)]
    def group_perms(groups):
        perms=[list(range(m))]
        for g in groups:
            if len(g)<=1: continue
            new=[]
            for p in perms:
                for q in itertools.permutations(g):
                    pp=list(p)
                    for a,b in zip(g,q): pp[a]=b
                    new.append(pp)
            perms=new
        return perms
    rp=group_perms(rowsets); cpp=group_perms(colsets)
    dimt=dim**m
    xs=list(itertools.product(range(dim),repeat=m))
    idx={x:i for i,x in enumerate(xs)}
    def build(perms,signed):
        rows=[]; cols=[]; vals=[]
        for p in perms:
            s=1
            if signed:
                seen=[False]*m
                for i in range(m):
                    if seen[i]: continue
                    Lc=0; j=i
                    while not seen[j]:
                        seen[j]=True; j=p[j]; Lc+=1
                    if Lc%2==0: s=-s
            for x in xs:
                y=tuple(x[p[k]] for k in range(m))
                rows.append(idx[y]); cols.append(idx[x]); vals.append(float(s))
        return sp.coo_matrix((vals,(rows,cols)),shape=(dimt,dimt)).tocsr()
    A=build(rp,False); Bm=build(cpp,True)
    r=schur_1n(lam,dim)
    rng=np.random.default_rng(seed)
    R=rng.standard_normal((dimt,r+40))
    Y=A@(Bm@R)
    S=np.linalg.svd(Y,compute_uv=False)
    rr=int(np.sum(S>tol*max(1.0,S[0])))
    Qf,_=np.linalg.qr(Y)
    Qf=Qf[:,:max(rr,r)]
    C=Qf.T@(A@(Bm@Qf))
    w,Vv=np.linalg.eigh((C+C.T)/2)
    idx2=np.argsort(-np.abs(w))[:r]
    Q=Qf@Vv[:,idx2]
    Q,_=np.linalg.qr(Q)
    return Q
needed=set()
for counts,parts,mval,dval in blocks:
    for a in range(5): needed.add((a,parts[a]))
Qs={}
print('needed bases:',len(needed),flush=True)
for a,part in sorted(needed,key=lambda x:(-sum(x[1]),x[0])):
    if sum(part)==0:
        Qs[(a,part)]=np.ones((1,1)); continue
    Q=young_Q(part,nn[a])
    Qs[(a,part)]=Q
    print('Q alpha=%d part=%s shape %s t=%.1f'%(a,str(part),str(Q.shape),time.time()-t0),flush=True)
with open('n7_setup.pkl','wb') as f:
    pickle.dump({'blocks':blocks,'binfo':binfo,'Qs':Qs,'nn':nn,'n_total':n_total},f,protocol=4)
print('saved n7_setup.pkl; total t=%.1f s'%(time.time()-t0))
