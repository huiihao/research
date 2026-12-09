"""DECISIVE n=2 q15 test in the natural coset basis (no eigh gauge, no eigensolver).

range(e15) was verified to be exactly (range(e3) (x) range(e2)) + (range(e2) (x) range(e3)),
dim 12+12. In the orthonormal basis
    Bbasis = [ U3(x)U2 (12 cols) | U2(x)U3 (12 cols) ]
the compression of the orbital E_j is an exact matrix identity:
    block11 = B3[t](x)A2[u] + B3[u](x)A2[t],
    block22 = A2[t](x)B3[u] + A2[u](x)B3[t],
    block12 = block21 = 0,
where B3[t]=U3^dag L_t U3 (3x3) and A2[t]=U2^dag L_t U2 (4x4, = I_2 (x) B2[t]).
For t==u the single-product versions. Any deviation is a real failure.
"""
import numpy as np, itertools
from collections import defaultdict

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
eM3=[eq for q,tr,dim,eq in loc if dim==9][0]
eM2=[eq for q,tr,dim,eq in loc if dim==4][0]
def rb(e,tol=1e-8):
    w,Vv=np.linalg.eigh((e+e.conj().T)/2); return Vv[:,w>0.5]
U3=rb(eM3); U2=rb(eM2)
B3=np.array([U3.conj().T@L[t]@U3 for t in range(16)])
A2=np.array([U2.conj().T@L[t]@U2 for t in range(16)])
# global orbitals
X=[(l1,l2) for l1 in labels for l2 in labels]
groups=defaultdict(list)
for ia,A in enumerate(X):
    for ib,Bb in enumerate(X):
        groups[tuple(sorted((ltype[(A[0],Bb[0])],ltype[(A[1],Bb[1])])))].append((ia,ib))
keys=sorted(groups)
Eorb=np.zeros((136,256,256))
for j,k in enumerate(keys):
    for (ia,ib) in groups[k]: Eorb[j,ia,ib]+=1.0
# sanity: Eorb[j] == L_t(x)L_u + L_u(x)L_t in the physical 256 space
def kronloc(t,u):
    return np.kron(L[t],L[u])+np.kron(L[u],L[t]) if t!=u else np.kron(L[t],L[t])
print('orbital = sum of local orbit sums: max residual %.1e'%max(
    np.linalg.norm(Eorb[j]-kronloc(*k)) for j,k in enumerate(keys)))
# coset basis
cols=[]
for a in range(3):
    for c in range(4):
        cols.append(np.kron(U3[:,a],U2[:,c]))
for c in range(4):
    for a in range(3):
        cols.append(np.kron(U2[:,c],U3[:,a]))
Bbasis=np.array(cols).T   # 256 x 24
print('Bbasis orth %.1e'%np.linalg.norm(Bbasis.conj().T@Bbasis-np.eye(24)))
# check same range as e15
e15=None
Ecoef=np.load('gt_center_idem.npy')
e15=np.einsum('i,ijk->jk',Ecoef[15],Eorb)
wv,Vv=np.linalg.eigh((e15+e15.conj().T)/2); Q15=Vv[:,wv>0.5]
print('projector agreement Bbasis vs Q15: %.1e'%np.linalg.norm(Bbasis@Bbasis.conj().T-Q15@Q15.conj().T))
# exact block test
I3=np.eye(3); I4=np.eye(4)
def M12(t,u):
    if t==u: return np.kron(B3[t],A2[t])
    return np.kron(B3[t],A2[u])+np.kron(B3[u],A2[t])
def M12p(t,u):
    if t==u: return np.kron(A2[t],B3[t])
    return np.kron(A2[t],B3[u])+np.kron(A2[u],B3[t])
worst=0.0; wkey=None
for j,k in enumerate(keys):
    C=Bbasis.conj().T@Eorb[j]@Bbasis
    Tgt=np.zeros((24,24),dtype=complex)
    Tgt[:12,:12]=M12(*k)
    Tgt[12:,12:]=M12p(*k)
    r=np.linalg.norm(C-Tgt)/max(np.linalg.norm(Tgt),1e-14)
    if r>worst: worst=r; wkey=k
print('EXACT block identity: worst relative residual %.3e at key'%worst, wkey)
# per-class max
for cls,sel in [('t==u',[(t,t) for t in range(16)]),
                ('t!=u',[(t,u) for t in range(16) for u in range(t+1,16)])]:
    mx=0.0
    for k in sel:
        C=Bbasis.conj().T@Eorb[keys.index(k)]@Bbasis
        Tgt=np.zeros((24,24),dtype=complex); Tgt[:12,:12]=M12(*k); Tgt[12:,12:]=M12p(*k)
        mx=max(mx,np.linalg.norm(C-Tgt)/max(np.linalg.norm(Tgt),1e-14))
    print(cls,'max residual %.3e'%mx)
np.save('n2_Bbasis.npy',Bbasis); np.save('n2_B3.npy',B3); np.save('n2_A2.npy',A2)
print('saved n2_Bbasis.npy n2_B3.npy n2_A2.npy')
