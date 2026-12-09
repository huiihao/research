"""n=4 control: local component data + Schur (Young symmetrizer) bases.

Local components of A_1 = Comm_Sp(C^16):
  q=4: M_3 algebra block (trivial irrep, multiplicity 3) -> B0[t] = U0^dag L_t U0 (3x3)
  q=3: M_2 algebra block (2-dim irrep, multiplicity 2) -> B1[t] aligned 2x2, local isotypic 4-dim
  q=0,1,2: three 1-dim scalar algebras (3-dim irreps, multiplicity 1) -> lambda_s[t]
           with e_s L_t e_s = lambda_s[t] I_3 ; lambda_s[t] = Tr(e_s L_t)/3
Schur bases: ON bases of the image of the Young symmetrizer c_lambda = a_lambda b_lambda
on (C^n)^{otimes m}, for m<=4 and lambda with <= n parts.
"""
import numpy as np, itertools
from math import factorial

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
L=[]
for o in lorbits:
    M=np.zeros((16,16))
    for (a,b) in o: M[li[a],li[b]]+=1.0
    L.append(M)
L=np.array(L); O=16
B=np.array([l.ravel() for l in L]); pinv=np.linalg.pinv(B.T)
Cst=np.zeros((O,O,O))
for i in range(O):
    for j in range(O): Cst[i,j]=pinv@(L[i]@L[j]).ravel()
cols=[]
for i in range(O):
    cols.append(np.concatenate([(L[i]@L[j]-L[j]@L[i]).ravel() for j in range(O)]))
Mc=np.array(cols).T
Uc,Sc,Vhc=np.linalg.svd(Mc); rank=int(np.sum(Sc>1e-9)); Zb=Vhc[rank:].conj().T
mZ=Zb.shape[1]
p=np.einsum('ia,jb,ijk->abk',Zb,Zb,Cst); Zp=np.linalg.pinv(Zb)
Cz=np.einsum('abk,lk->abl',p,Zp)
rng=np.random.default_rng(0); best=None
for tr in range(50):
    r=rng.standard_normal(mZ); Lz=np.einsum('c,cba->ab',r,Cz)
    w,V=np.linalg.eig(Lz); sep=float(np.min(np.abs(np.subtract.outer(w,w)+np.eye(mZ))))
    if best is None or sep>best[0]: best=(sep,V,w)
sep,V,w=best
E=[]
for q in range(mZ):
    v=V[:,q]; pv=np.einsum('a,b,abc->c',v,v,Cz)
    ratio=np.vdot(v,pv)/np.vdot(v,v); E.append(v/ratio)
E=np.array(E).T; Ecoef_loc=E.T@Zb.T
loc=[]
for q in range(mZ):
    eq=sum(Ecoef_loc[q,i]*L[i] for i in range(O))
    tr=float(np.trace(eq).real)
    mats=np.array([(eq@L[i]@eq).ravel() for i in range(O)]).T
    dim=int(np.linalg.matrix_rank(mats,tol=1e-6))
    loc.append((q,tr,dim,eq))
print('local components (q,trace,dim):',[(q,round(t,4),d) for q,t,d,_ in loc])
eM3=[eq for q,t,d,eq in loc if d==9][0]
eM2=[eq for q,t,d,eq in loc if d==4][0]
eScal=[eq for q,t,d,eq in loc if d==1]
assert len(eScal)==3
def rb(e,tol=1e-8):
    w,Vv=np.linalg.eigh((e+e.conj().T)/2); return Vv[:,w>0.5]
U0=rb(eM3); U1=rb(eM2)
B0=np.array([U0.conj().T@L[t]@U0 for t in range(16)])
A1raw=np.array([U1.conj().T@L[t]@U1 for t in range(16)])
# align the local M2 isotypic space V2 (x) W2
rng=np.random.default_rng(21)
for trial in range(100):
    c=rng.standard_normal(16); Ac=np.einsum('t,tij->ij',c,A1raw)
    ev=np.linalg.eigvals(Ac)
    if np.min(np.abs(np.subtract.outer(ev,ev)+np.eye(4)))>1e-2: break
evr=np.round(ev,6); uniq=[]
for z in evr:
    if not any(abs(z-u)<1e-5 for u in uniq): uniq.append(z)
P1=(Ac-uniq[1]*np.eye(4))/(uniq[0]-uniq[1]); P2=np.eye(4)-P1
def rb2(P):
    w,Vv=np.linalg.eigh((P+P.conj().T)/2); return Vv[:,w>0.5]
Q1=rb2(P1); Q2=rb2(P2); Qb=np.hstack([Q1,Q2])
for trial2 in range(100):
    c2=rng.standard_normal(16); Ac2=np.einsum('t,tij->ij',c2,A1raw)
    a12=(Qb.conj().T@Ac2@Qb)[:2,2:]
    if np.linalg.norm(a12)>0.1: break
U_,s_,Vt_=np.linalg.svd(a12); W=U_@Vt_
O1=np.hstack([Q1,Q2@W.conj().T])
A1a=np.array([O1.conj().T@A1raw[t]@O1 for t in range(16)])
B1=np.zeros((16,2,2),dtype=complex); err=0.0
for t in range(16):
    B1[t]=A1a[t][::2,::2]
    err=max(err,np.linalg.norm(A1a[t]-np.kron(B1[t],np.eye(2))))
print('M2 alignment residual %.2e'%err)
U1a=U1@O1
lam=np.zeros((3,16),dtype=complex)
for s in range(3):
    es=eScal[s]
    for t in range(16):
        lam[s,t]=np.trace(es@L[t])/3.0
print('scalar blocks lambda_s[t] (s=0,1,2):')
for s in range(3): print(s,np.round(lam[s],4))
# sanity: local algebra reconstruction on a random element
c=rng.standard_normal(16); Lc=np.einsum('t,tij->ij',c,L)
rec=np.zeros((16,16),dtype=complex)
rec+=U0@np.einsum('t,tij->ij',c,B0)@U0.conj().T
U1a_basis=U1a
rec+=U1a_basis@np.einsum('t,tij->ij',c,A1a)@U1a_basis.conj().T
for s in range(3):
    rec+=np.einsum('t,t->',c,lam[s])*(eScal[s])
print('local algebra reconstruction residual %.2e'%np.linalg.norm(rec-Lc))

# ---------------- Young symmetrizer bases ----------------
def partitions(n,maxpart=None):
    if maxpart is None: maxpart=n
    if n==0: return [()]
    out=[]
    for k in range(min(n,maxpart),0,-1):
        for rest in partitions(n-k,k): out.append((k,)+rest)
    return out
def perm_operator(m, perm, n):
    # permutation of tensor factors: (P v)[x] = v[x_perm] ; build as matrix on (C^n)^m
    dim=n**m
    P=np.zeros((dim,dim))
    for x in itertools.product(range(n),repeat=m):
        idx=0
        for k in range(m): idx=idx*n+x[k]
        y=tuple(x[perm[k]] for k in range(m))
        jdx=0
        for k in range(m): jdx=jdx*n+y[k]
        P[jdx,idx]=1.0
    return P
def young_basis(lam,n,tol=1e-8):
    m=sum(lam)
    if m==0: return np.ones((1,1))
    rows=[]; cols=[]
    # row symmetrizer: permutations within each row
    rowgroups=[]; colgroups=[]
    pos=[]
    for i,row in enumerate(lam):
        for j in range(row): pos.append((i,j))
    idxof={p:k for k,p in enumerate(pos)}
    # build row permutation group as product of symmetric groups
    def group_perms(groups):
        # groups: list of lists of positions; generate all products
        perms=[list(range(m))]
        for g in groups:
            if len(g)<=1: continue
            new=[]
            for p in perms:
                for q in itertools.permutations(g):
                    pp=list(p)
                    for a,b in zip(g,q): pp[idxof[a]]=idxof[b]
                    new.append(pp)
            perms=new
        return perms
    rowperms=group_perms([[pos[k] for k in range(m) if pos[k][0]==i] for i in range(len(lam))])
    colperms=[]
    maxcol=max(lam) if lam else 0
    colgroups=[[pos[k] for k in range(m) if pos[k][1]==j] for j in range(maxcol)]
    colperms=group_perms(colgroups)
    dim=n**m
    A=np.zeros((dim,dim))
    for p in rowperms: A+=perm_operator(m,p,n)
    Bm=np.zeros((dim,dim))
    for p in colperms:
        sgn=1
        # sign of the permutation
        q=list(range(m));
        for a,b in enumerate(p):
            pass
        # compute sign from cycle decomposition of p
        seen=[False]*m; s=1
        for i in range(m):
            if seen[i]: continue
            L=0; j=i
            while not seen[j]:
                seen[j]=True; j=p[j]; L+=1
            if L%2==0: s=-s
        Bm+=s*perm_operator(m,p,n)
    C=A@Bm
    U,S,Vh=np.linalg.svd(C)
    r=int(np.sum(S>tol*max(1,S[0])))
    return U[:,:r]
# verify Schur dimensions
from functools import lru_cache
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
for n in [3,2]:
    for m in range(0,5):
        for lam_t in partitions(m):
            if len(lam_t)>n: continue
            Qb=young_basis(lam_t,n)
            ok='OK' if Qb.shape[1]==schur_1n(lam_t,n) else 'MISMATCH'
            print('n=%d lam=%s dim %d expected %d %s'%(n,lam_t,Qb.shape[1],schur_1n(lam_t,n),ok))
np.savez('n4_local.npz',L=L,B0=B0,B1=B1,lam=lam,U0=U0,U1a=U1a,eScal=np.array(eScal))
print('saved n4_local.npy')
