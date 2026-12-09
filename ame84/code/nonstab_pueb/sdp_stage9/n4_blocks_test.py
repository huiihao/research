"""n=4 control: block builder + trace identity validation.

Builds the 108 blocks (counts over 5 local components, Young partitions) and the
block matrices X_rho(j) of orbital sums, then checks
    Tr(E_j) = sum_rho d_rho Tr(X_rho(j))
for test orbitals. This tests the general formula across all component types
(including the three 3-dim scalar irreps and multi-class tensor products).
"""
import numpy as np, itertools
from math import factorial
d=np.load('n4_local.npz')
L=d['L']; B0=d['B0']; B1=d['B1']; lam=d['lam']   # lam shape (3,16)
eScal=d['eScal']
# Young basis (same construction as n4_local_and_schur.py)
def perm_operator(m, perm, n):
    dim=n**m; P=np.zeros((dim,dim))
    for x in itertools.product(range(n),repeat=m):
        idx=0
        for k in range(m): idx=idx*n+x[k]
        y=tuple(x[perm[k]] for k in range(m))
        jdx=0
        for k in range(m): jdx=jdx*n+y[k]
        P[jdx,idx]=1.0
    return P
def group_perms(groups, m):
    perms=[list(range(m))]
    for g in groups:
        if len(g)<=1: continue
        idxof={p:k for k,p in enumerate(g)}
        new=[]
        for p in perms:
            for q in itertools.permutations(g):
                pp=list(p)
                for a,b in zip(g,q): pp[a]=b
                new.append(pp)
        perms=new
    return perms
def young_basis(lam,n,tol=1e-8):
    m=sum(lam)
    if m==0: return np.ones((1,1))
    pos=[(i,j) for i,row in enumerate(lam) for j in range(row)]
    idxof={p:k for k,p in enumerate(pos)}
    rowsets=[[k for k in range(m) if pos[k][0]==i] for i in range(len(lam))]
    maxcol=max(lam)
    colsets=[[k for k in range(m) if pos[k][1]==j] for j in range(maxcol)]
    rowperms=group_perms(rowsets,m)
    colperms=group_perms(colsets,m)
    dim=n**m
    A=np.zeros((dim,dim))
    for p in rowperms: A+=perm_operator(m,p,n)
    Bm=np.zeros((dim,dim))
    for p in colperms:
        seen=[False]*m; s=1
        for i in range(m):
            if seen[i]: continue
            Lc=0; j=i
            while not seen[j]:
                seen[j]=True; j=p[j]; Lc+=1
            if Lc%2==0: s=-s
        Bm+=s*perm_operator(m,p,n)
    C=A@Bm
    U,S,Vh=np.linalg.svd(C)
    r=int(np.sum(S>tol*max(1.0,S[0])))
    return U[:,:r]
def partitions(n,maxpart=None):
    if maxpart is None: maxpart=n
    if n==0: return [()]
    out=[]
    for k in range(min(n,maxpart),0,-1):
        for rest in partitions(n-k,k): out.append((k,)+rest)
    return out
from functools import lru_cache
@lru_cache(None)
def hook_dim(lam):
    n=sum(lam)
    if n==0: return 1
    d=factorial(n)
    for i,row in enumerate(lam):
        for j in range(row):
            right=row-j-1
            below=sum(1 for r in lam[i+1:] if r>j)
            d//=(right+below+1)
    return d
@lru_cache(None)
def schur_1n(lam,n):
    if sum(lam)==0: return 1
    num=1; den=1
    for i,row in enumerate(lam):
        for j in range(row):
            right=row-j-1
            below=sum(1 for r in lam[i+1:] if r>j)
            h=right+below+1
            num*=(n+j-i); den*=h
    assert num%den==0
    return num//den
dn=[1,2,3,3,3]; nn=[3,2,1,1,1]
# enumerate blocks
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
n_total=4
rec(0,[],[])
print('blocks',len(blocks),'sum m^2',sum(m*m for _,_,m,_ in blocks),'sum m*d',sum(m*dd for _,_,m,dd in blocks))
# local block matrices per component and type
def Mb(alpha,t):
    if alpha==0: return B0[t]
    if alpha==1: return B1[t]
    return np.array([[lam[alpha-2,t]]])
# precompute class operators for (alpha, partition, tuple) lazily
from functools import lru_cache
@lru_cache(None)
def class_op(alpha,part_tuple,tuple_types):
    # part_tuple hashable tuple; tuple_types tuple of local types in this class
    part=list(part_tuple)
    nm=sum(part)
    if nm==0: return np.ones((1,1),dtype=complex)
    Q=young_basis(part,nn[alpha])
    n=nn[alpha]
    M=np.ones((1,1),dtype=complex)
    for t in tuple_types:
        M=np.kron(M,Mb(alpha,t))
    return Q.conj().T@M@Q
def site_class(counts):
    # canonical assignment: consecutive groups of sites per component
    cls=[]; alpha=0
    for a,c in enumerate(counts):
        cls += [a]*c
    return cls
def distinct_perms(mult):
    seen=set()
    for p in itertools.permutations(range(n_total)):
        key=tuple(mult[i] for i in p)
        if key in seen: continue
        seen.add(key); yield key
def block_of_orbit(counts,parts,mult):
    cls=site_class(counts)
    sites_by_class={a:[s for s in range(n_total) if cls[s]==a] for a in range(5)}
    # collect the class operators per permutation, then sum the Kronecker products
    perms=list(distinct_perms(mult))
    acc=None
    for perm in perms:
        Y=None
        for a in range(5):
            sites=sites_by_class[a]
            if not sites: continue
            Xa=class_op(a,parts[a],tuple(perm[s] for s in sites))
            Y=Xa if Y is None else np.kron(Y,Xa)
        acc=Y if acc is None else acc+Y
    return acc
# test orbitals and trace identity
def tr_Ej(mult):
    # number of A with (A,A) having type multiset mult
    cnt=0
    for A in itertools.product(range(16),repeat=n_total):
        # local type of (a,a): a=label index; need the type of (label,label)
        # build local pair types from the label: type of (v,v)
        ts=[]
        ok=True
        for s in range(n_total):
            # label index -> (a,b) in Z4^2; the pair is (l,l)
            lab=labels[A[s]]
            ts.append(ltype[(lab,lab)])
        if tuple(sorted(ts))==tuple(sorted(mult)): cnt+=1
    return cnt
# need labels and ltype
# rebuild them
def det(A): return (A[0][0]*A[1][1]-A[0][1]*A[1][0])%4
def mm(A,B): return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(2))%4 for j in range(2)) for i in range(2))
J=((0,1),(3,0))
def is_sp(A):
    AT=tuple(zip(*A)); return mm(mm(AT,J),A)==tuple(tuple(x%4 for x in r) for r in J)
labels=[(a,b) for a in range(4) for b in range(4)]
li={l:i for i,l in enumerate(labels)}
Sp=[A for A in [((a,b),(c,d)) for a,b,c,d in itertools.product(range(4),repeat=4)] if det(A)%2==1 and is_sp(A)]
def act(A,v): return ((A[0][0]*v[0]+A[0][1]*v[1])%4,(A[1][0]*v[0]+A[1][1]*v[1])%4)
seen=set(); lorbits=[]
for a in labels:
    for b in labels:
        if (a,b) in seen: continue
        o=set((act(S,a),act(S,b)) for S in Sp); seen|=o; lorbits.append(sorted(o))
ltype={}
for t,o in enumerate(lorbits):
    for p in o: ltype[p]=t
tests=[(0,0,0,0),(4,4,4,4),(15,15,15,15),(0,1,2,3),(5,12,15,7),(4,4,5,5),(4,6,7,8),(0,0,4,4),(2,3,4,5)]
# restrict to blocks with m>0 and d>0 (all)
worst=0.0
for mult in tests:
    mult=tuple(sorted(mult))
    tot=0.0
    for counts,parts,mval,dval in blocks:
        X=block_of_orbit(counts,parts,mult)
        assert X.shape==(mval,mval),(X.shape,mval)
        tot+=dval*np.trace(X).real
    tr=tr_Ej(mult)
    print(mult,'Tr(E_j) direct',tr,' blocksum',round(tot,6),' diff %.2e'%abs(tot-tr))
    worst=max(worst,abs(tot-tr))
print('worst trace-identity deviation %.2e'%worst)
