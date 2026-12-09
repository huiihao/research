"""Debug: compute the 17 minimal central idempotents from the common
eigenvectors of the center multiplication, normalized to idempotents."""
import numpy as np
Cst=np.load('gt_Cst.npy'); Zb=np.load('gt_Zb.npy')
O=Cst.shape[0]; mZ=Zb.shape[1]
p=np.einsum('ia,jb,ijk->abk',Zb,Zb,Cst)
Zp=np.linalg.pinv(Zb)
Cz=np.einsum('abk,lk->abl',p,Zp)
print('Cz shape',Cz.shape)
rng=np.random.default_rng(0)
best=None
for tr in range(50):
    r=rng.standard_normal(mZ)
    L=np.einsum('c,cba->ab',r,Cz)
    w,V=np.linalg.eig(L)
    sep=float(np.min(np.abs(np.subtract.outer(w,w)+np.eye(mZ))))
    if best is None or sep>best[0]:
        best=(sep,V,w)
sep,V,w=best
print('separation',sep)
# each eigenvector v_q is an idempotent up to scale: v v = chi(v) v
E=[]
for q in range(mZ):
    v=V[:,q]
    # product v*v coefficients: sum_{a,b} v_a v_b Cz[a,b,c]
    pv=np.einsum('a,b,abc->c',v,v,Cz)
    # v*v should be proportional to v (eigenvector property)
    ratio=np.vdot(v,pv)/np.vdot(v,v)
    resid=np.linalg.norm(pv-ratio*v)
    e=v/ratio if abs(ratio)>1e-12 else v
    E.append(e)
    if q<3: print('q',q,'ratio',ratio,'resid',resid)
E=np.array(E).T  # mZ x mZ, columns idempotents in center coordinates
# idempotents in the E basis
Ecoef=E.T@Zb.T  # 17 x O
print('orthogonality:',np.max(np.abs(E.T@E-np.diag(np.diag(E.T@E)))))
# multiplication of idempotents: e_q e_r
err=0.0
for q in range(mZ):
    for r in range(mZ):
        pv=np.einsum('a,b,abc->c',E[:,q],E[:,r],Cz)
        target=E[:,q] if q==r else 0
        err=max(err,np.linalg.norm(pv-target))
print('idempotent algebra max error:',err)
# identity coefficients and sum check
import scipy.sparse as sp, itertools
from collections import defaultdict
def det(A): return (A[0][0]*A[1][1]-A[0][1]*A[1][0])%4
def mm(A,B): return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(2))%4 for j in range(2)) for i in range(2))
J=((0,1),(3,0))
def is_sp(A):
    AT=tuple(zip(*A)); return mm(mm(AT,J),A)==tuple(tuple(x%4 for x in r) for r in J)
labels=[(a,b) for a in range(4) for b in range(4)]
Sp=[A for A in [((a,b),(c,d)) for a,b,c,d in itertools.product(range(4),repeat=4)]
    if det(A)%2==1 and is_sp(A)]
def act(A,v): return ((A[0][0]*v[0]+A[0][1]*v[1])%4,(A[1][0]*v[0]+A[1][1]*v[1])%4)
seen=set(); lorbits=[]
for a in labels:
    for b in labels:
        if (a,b) in seen: continue
        o=set((act(S,a),act(S,b)) for S in Sp); seen|=o; lorbits.append(sorted(o))
ltype={}
for t,o in enumerate(lorbits):
    for p in o: ltype[p]=t
X=[tuple(int(v) for v in A) for A in itertools.product(range(4),repeat=4)]
groups=defaultdict(list)
for ia,A in enumerate(X):
    for ib,B_ in enumerate(X):
        tt=[ltype[((A[2*s],A[2*s+1]),(B_[2*s],B_[2*s+1]))] for s in range(2)]
        groups[tuple(sorted(tt))].append((ia,ib))
keys=sorted(groups.keys())
E1=[sp.lil_matrix((256,256)) for _ in range(O)]
for oi,k in enumerate(keys):
    for (ia,ib) in groups[k]: E1[oi][ia,ib]=1.0
Bmat=np.array([e.toarray().ravel() for e in E1])
cid=np.linalg.lstsq(Bmat.T,np.eye(256).ravel(),rcond=None)[0]
alpha=np.linalg.lstsq(Zb,cid,rcond=None)[0]
print('sum idempotents vs identity:',np.linalg.norm(E.sum(axis=1)-alpha))
np.save('gt_center_idem.npy',Ecoef)
