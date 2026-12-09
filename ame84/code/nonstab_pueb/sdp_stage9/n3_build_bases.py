"""Build and save the n=3 (2,1) isotypic bases Q72, Q36 (4096 x 72/36),
the S3 site-permutation compressions, and the 816-key list.

Uses the local central idempotents e3 (M3) and e2 (M2), the three site
assignments, and the S2 swap of the M3 pair for each assignment:
  E_sym = sum_i (A_i + P_i A_i)/2,  E_alt = sum_i (A_i - P_i A_i)/2.
Randomized range finding for the 72/36-dim ranges.
"""
import numpy as np, itertools
t0=0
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
L=[]
for o in lorbits:
    M=np.zeros((16,16))
    for (a,b) in o: M[li[a],li[b]]+=1.0
    L.append(M)
L=np.array(L)
# local center idempotents (as in n3_build_test)
B=np.array([l.ravel() for l in L]); pinv=np.linalg.pinv(B.T); O=16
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
    v=V[:,q]; pv=np.einsum('a,b,abc->c',v,v,Cz); ratio=np.vdot(v,pv)/np.vdot(v,v)
    E.append(v/ratio)
E=np.array(E).T; Ecoef=E.T@Zb.T
info=[]
for q in range(mZ):
    eq=sum(Ecoef[q,i]*L[i] for i in range(O))
    mats=np.array([(eq@L[i]@eq).ravel() for i in range(O)]).T
    info.append((q,float(np.trace(eq).real),int(np.linalg.matrix_rank(mats,tol=1e-6)),eq))
e3=[eq for q,t,d,eq in info if d==9][0]
e2=[eq for q,t,d,eq in info if d==4][0]
def at(mats):
    out=np.array([[1.0+0j]])
    for s in range(3): out=np.kron(out,mats[s])
    return out
A=[]
for i in range(3):
    mats=[e3,e3,e3]; mats[i]=e2
    A.append(at(mats))
def swap_sites(i,j):
    P=np.zeros((4096,4096),dtype=complex)
    for x in itertools.product(range(16),repeat=3):
        y=list(x); y[i],y[j]=y[j],y[i]
        P[sum(y[k]*16**(2-k) for k in range(3)), sum(x[k]*16**(2-k) for k in range(3))]=1.0
    return P
swapidx={0:(1,2),1:(0,2),2:(0,1)}
Es=np.zeros((4096,4096),dtype=complex); Ea=np.zeros((4096,4096),dtype=complex)
Ps=[]
for i in range(3):
    P=swap_sites(*swapidx[i]); Ps.append(P)
    Es+=0.5*(A[i]+P@A[i]); Ea+=0.5*(A[i]-P@A[i])
def range_basis(E,rank,tag):
    Om=np.random.default_rng(1).standard_normal((4096,rank+20))+1j*np.random.default_rng(2).standard_normal((4096,rank+20))
    Y=E@Om
    Qf,_=np.linalg.qr(Y)
    C=Qf.conj().T@E@Qf
    w,Vv=np.linalg.eigh(C)
    idx=np.argsort(-np.abs(w))[:rank]
    Q=Qf@Vv[:,idx]
    Q,_=np.linalg.qr(Q)
    print(tag,'rank',rank,'residual',np.linalg.norm(E@Q-Q))
    return Q
Q72=range_basis(Es,72,'Q72'); Q36=range_basis(Ea,36,'Q36')
np.savez('n3_isotypic_bases.npz',Q72=Q72,Q36=Q36,
         Psym=np.array([Q72.conj().T@Ps[0]@Q72]),Palt=np.array([Q36.conj().T@Ps[0]@Q36]))
# key list of 816 multisets of 3 local types
keys=list(itertools.combinations_with_replacement(range(16),3))
print('keys:',len(keys))
np.savez('n3_keys.npz',keys=np.array(keys),lorbit_sizes=np.array([len(o) for o in lorbits]))
print('saved n3_isotypic_bases.npz, n3_keys.npz')
