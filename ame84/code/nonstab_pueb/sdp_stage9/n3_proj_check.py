"""Independent check of the n=3 (2,1) isotypic projectors.

Local central idempotents e3 (M3, rank 3) and e2 (M2, rank 4) of
A_1 = Comm_Sp(C^16) = M3 + M2 + C^3 (complex Wedderburn).

For each choice i of the M2 site: A_i = e3 (x) e3 (x) e2 (site order 0,1,2).
The two M3 sites are the other two; P_i swaps them.
The CORRECT S2 projectors inside range(A_i) are
    Q_sym,i = (1/2)(A_i + P_i A_i) = ((1+P_i)/2) A_i ,
    Q_alt,i = (1/2)(A_i - P_i A_i) = ((1-P_i)/2) A_i ,
NOT 0.5(A_i +- P_i A_i P_i): since [A_i,P_i]=0, P_i A_i P_i = A_i, so the
naive expression gives E_alt=0 and E_sym=sum A_i (rank 108, no split).
Predicted ranks: Q_sym,i: (tr A_i + tr P_i A_i)/2 = (36+12)/2 = 24;
                 Q_alt,i: (36-12)/2 = 12; totals 72 and 36.

Range bases are built from the local isotypic bases (cheap, no 4096^2 dense).
"""
import numpy as np, itertools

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
    for j in range(O):
        Cst[i,j]=pinv@(L[i]@L[j]).ravel()
# center of the local algebra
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
    E.append(v/ratio)
E=np.array(E).T
Ecoef=E.T@Zb.T   # mZ x O
comp=[]
for q in range(mZ):
    eq=sum(Ecoef[q,i]*L[i] for i in range(O))
    tr=float(np.trace(eq).real)
    mats=np.array([(eq@L[i]@eq).ravel() for i in range(O)]).T
    dim=int(np.linalg.matrix_rank(mats,tol=1e-6))
    comp.append((q,tr,dim,eq))
print('local components (q,trace,dim):',[(q,round(t,4),d) for q,t,d,_ in comp])
e3=[eq for q,t,d,eq in comp if d==9][0]
e2=[eq for q,t,d,eq in comp if d==4][0]
for tag,e in [('e3',e3),('e2',e2)]:
    e=(e+e.conj().T)/2
    print(tag,'trace',round(float(np.trace(e).real),8),'rank',np.linalg.matrix_rank(e,tol=1e-8),
          'idem %.1e'%np.linalg.norm(e@e-e),'herm %.1e'%np.linalg.norm(e-e.conj().T))

def range_basis(e,tol=1e-8):
    w,V=np.linalg.eigh((e+e.conj().T)/2)
    return V[:,w>0.5]
U3=range_basis(e3); U2=range_basis(e2)
print('U3',U3.shape,'U2',U2.shape)
I16=np.eye(16)
def kron3(A,Bc,C):
    return np.kron(np.kron(A,Bc),C)
Qs=[]; Qa=[]
for i in range(3):
    mats=[U3,U3,U3]; mats[i]=U2
    B36=kron3(*mats)          # 4096 x 36
    # swap the two non-i axes via a tensor transpose (no dense permutation)
    other=[s for s in range(3) if s!=i]
    perm=list(range(4)); perm[other[0]],perm[other[1]]=perm[other[1]],perm[other[0]]
    B36sw=B36.reshape(16,16,16,36).transpose(perm).reshape(4096,36)
    M=(B36sw.conj().T@B36)   # 36x36 compression of P_i
    print('i=%d ||M-M^dag|| %.1e  ||M^2-I|| %.1e'%(i,np.linalg.norm(M-M.conj().T),np.linalg.norm(M@M-np.eye(36))))
    ws,Vs=np.linalg.eigh((M+M.conj().T)/2)
    Vp=Vs[:,ws>0.5]; Vm=Vs[:,ws<-0.5]
    Qs.append(B36@Vp); Qa.append(B36@Vm)
    print('  dim +1/-1:',Vp.shape[1],Vm.shape[1])
Q72=np.hstack(Qs); Q36=np.hstack(Qa)
print('Q72',Q72.shape,'Q36',Q36.shape)
print('orthonormal Q72: %.1e'%np.linalg.norm(Q72.conj().T@Q72-np.eye(Q72.shape[1])))
print('orthonormal Q36: %.1e'%np.linalg.norm(Q36.conj().T@Q36-np.eye(Q36.shape[1])))
print('cross orthogonal: %.1e'%np.linalg.norm(Q72.conj().T@Q36))
P72=Q72@Q72.conj().T; P36=Q36@Q36.conj().T
print('projector idem 72: %.1e 36: %.1e'%(np.linalg.norm(P72@P72-P72),np.linalg.norm(P36@P36-P36)))
# total (2,1) central idempotent
Ptot=P72+P36
# sum_i A_i as a tensor operator, built from e3,e2
Asum=np.zeros((4096,4096),dtype=complex)
for i in range(3):
    mats=[e3,e3,e3]; mats[i]=e2
    Asum+=kron3(*mats)
print('||(P72+P36) - sum_i A_i|| = %.1e'%np.linalg.norm(Ptot-Asum))
print('rank(P72+P36) =',np.linalg.matrix_rank(Ptot,tol=1e-6))
np.save('n3_Q72.npy',Q72); np.save('n3_Q36.npy',Q36)
print('saved n3_Q72.npy n3_Q36.npy')
