"""Sparse Schur module bases (Young symmetrizer image) for local dimensions
d<=3 and up to 7 tensor factors.  Single-row partitions use the symmetric
power basis; other partitions use sparse permutation operators and randomized
range finding.  Same image as the dense young_basis of n4_blocks_test, in a
different (gauge) basis.
"""
import numpy as np, itertools
from functools import lru_cache
from math import factorial
import scipy.sparse as sp

@lru_cache(None)
def schur_1n(part,dim):
    if sum(part)==0: return 1
    num=1; den=1
    for i,row in enumerate(part):
        for j in range(row):
            right=row-j-1
            below=sum(1 for r in part[i+1:] if r>j)
            h=right+below+1
            num*=(dim+j-i); den*=h
    assert num%den==0
    return num//den

def sym_Q(m,dim):
    mults=list(itertools.combinations_with_replacement(range(dim),m))
    idx={x:i for i,x in enumerate(itertools.product(range(dim),repeat=m))}
    Q=np.zeros((dim**m,len(mults)))
    for col,mu in enumerate(mults):
        perms=list(set(itertools.permutations(mu)))
        for p in perms: Q[idx[p],col]+=1.0/np.sqrt(len(perms))
    return Q

@lru_cache(None)
def young_Q(part,dim,tol=1e-8):
    part=tuple(part)
    m=sum(part)
    if m==0: return np.ones((1,1))
    if len(part)==1: return sym_Q(m,dim)
    pos=[(i,j) for i,row in enumerate(part) for j in range(row)]
    rowsets=[[k for k in range(m) if pos[k][0]==i] for i in range(len(part))]
    maxcol=max(part)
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
    r=schur_1n(part,dim)
    rng=np.random.default_rng(0)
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
