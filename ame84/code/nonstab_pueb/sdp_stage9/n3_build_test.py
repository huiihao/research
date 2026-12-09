"""Feasibility test for the n=3 (2,1) isotypic projectors.

Local central idempotents of A_1=M3+M2+C^3 on C^16; then the 3-site
assignments (two M3 sites + one M2 site) and the S2 swap of the M3 pair;
compute ranks and check whether the symmetric/antisymmetric parts give the
predicted isotypic dimensions 72 (lambda=(2)) and 36 (lambda=(1,1)).
"""
import numpy as np, itertools
# local orbital sums L_t (16x16)
def det(A): return (A[0][0]*A[1][1]-A[0][1]*A[1][0])%4
def mm(A,B): return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(2))%4 for j in range(2)) for i in range(2))
J=((0,1),(3,0))
def is_sp(A):
    AT=tuple(zip(*A)); return mm(mm(AT,J),A)==tuple(tuple(x%4 for x in r) for r in J)
labels=[(a,b) for a in range(4) for b in range(4)]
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
    for (a,b) in o: M[labels.index(a),labels.index(b)]+=1.0
    L.append(M)
L=np.array(L); O=16
# local structure constants and center
B=np.array([l.ravel() for l in L]); pinv=np.linalg.pinv(B.T)
Cst=np.zeros((O,O,O))
for i in range(O):
    for j in range(O):
        Cst[i,j]=pinv@(L[i]@L[j]).ravel()
# center
cols=[]
for i in range(O):
    col=[(L[i]@L[j]-L[j]@L[i]).ravel() for j in range(O)]
    cols.append(np.concatenate(col))
Mc=np.array(cols).T
Uc,Sc,Vhc=np.linalg.svd(Mc)
rank=int(np.sum(Sc>1e-9)); Zb=Vhc[rank:].conj().T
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
    ratio=np.vdot(v,pv)/np.vdot(v,v)
    e=v/ratio
    E.append(e)
E=np.array(E).T
Ecoef=E.T@Zb.T  # mZ x O
# identify local components: trace and algebra dim
info=[]
for q in range(mZ):
    eq=sum(Ecoef[q,i]*L[i] for i in range(O))
    tr=float(np.trace(eq).real)
    mats=np.array([(eq@L[i]@eq).ravel() for i in range(O)]).T
    dim=int(np.linalg.matrix_rank(mats,tol=1e-6))
    info.append((q,tr,dim,eq))
print('local components (q,trace,dim):',[(q,round(t,4),d) for q,t,d,_ in info])
e3=[eq for q,t,d,eq in info if d==9][0]
e2=[eq for q,t,d,eq in info if d==4][0]
print('e3 trace',round(float(np.trace(e3).real),6),'e2 trace',round(float(np.trace(e2).real),6))
# 3-site assignments A_i = tensor with e2 at site i, e3 elsewhere
I16=np.eye(16)
def at(site, mats):
    out=np.array([[1.0]])
    for s in range(3): out=np.kron(out,mats[s])
    return out
A=[]
for i in range(3):
    mats=[e3,e3,e3]; mats[i]=e2
    A.append(at(i,mats))
print('A_i ranks:',[np.linalg.matrix_rank(a,tol=1e-6) for a in A])
# S2 swap of the two M3 sites for each assignment
def swap_sites(i,j):
    P=np.zeros((16**3,16**3))
    for x in itertools.product(range(16),repeat=3):
        y=list(x); y[i],y[j]=y[j],y[i]
        P[sum(y[k]*16**(2-k) for k in range(3)), sum(x[k]*16**(2-k) for k in range(3))]=1.0
    return P
swapidx={0:(1,2),1:(0,2),2:(0,1)}
E_sym=np.zeros((4096,4096),dtype=complex); E_alt=np.zeros((4096,4096),dtype=complex)
for i in range(3):
    P=swap_sites(*swapidx[i])
    E_sym+=0.5*(A[i]+P@A[i])   # (1+P)/2 A = (A + P A)/2 (A commutes with P)
    E_alt+=0.5*(A[i]-P@A[i])
print('rank E_sym:',np.linalg.matrix_rank(E_sym,tol=1e-4),' expected 72')
print('rank E_alt:',np.linalg.matrix_rank(E_alt,tol=1e-4),' expected 36')
print('idempotent sym:',np.linalg.norm(E_sym@E_sym-E_sym))
print('idempotent alt:',np.linalg.norm(E_alt@E_alt-E_alt))
