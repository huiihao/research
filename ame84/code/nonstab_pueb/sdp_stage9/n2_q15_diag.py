"""n=2 q15 (M3M2) diagnostic: which local isotypic components build range(e15)?

If the M3M2 sector is the induced module from local components (M3 at one site,
M2 at the other), then range(e15) must be supported on the joint projectors
e_M3 (x) e_M2 and e_M2 (x) e_M3 only, with 12 dimensions each (24 total).
If the scalar/3-dim local components s_i appear, the 'admixture' explanation of
the probe deviations is confirmed and quantifies where it comes from.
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
# local wedge/center/idempotents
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
loc_comps=[]
for q in range(mZ):
    eq=sum(Ecoef_loc[q,i]*L[i] for i in range(O))
    tr=float(np.trace(eq).real)
    mats=np.array([(eq@L[i]@eq).ravel() for i in range(O)]).T
    dim=int(np.linalg.matrix_rank(mats,tol=1e-6))
    loc_comps.append((q,tr,dim,eq))
print('local components (q,trace,dim):',[(q,round(t,4),d) for q,t,d,_ in loc_comps])
names={}
for q,tr,d,eq in loc_comps:
    if d==9: names[q]='M3'
    elif d==4: names[q]='M2'
    else: names[q]='s%d'%q
print('name map:',names)

# global n=2 orbitals
X=[(l1,l2) for l1 in labels for l2 in labels]
groups=defaultdict(list)
for ia,A in enumerate(X):
    for ib,Bb in enumerate(X):
        groups[tuple(sorted((ltype[(A[0],Bb[0])],ltype[(A[1],Bb[1])])))].append((ia,ib))
keys=sorted(groups)
print('num orbitals:',len(keys),' first keys:',keys[:4],' index (0,13):',keys.index((0,13)))
Eorb=[]
for k in keys:
    M=np.zeros((256,256))
    for (ia,ib) in groups[k]: M[ia,ib]+=1.0
    Eorb.append(M)
Eorb=np.array(Eorb)
np.save('n2_Eorb_diag.npy',Eorb)  # 136x256x256 float64 ~71MB

Ecoef=np.load('gt_center_idem.npy')
print('gt_center_idem shape',Ecoef.shape)
e15=np.einsum('i,ijk->jk',Ecoef[15],Eorb)
print('e15 herm %.1e idem %.1e trace %.3f rank %d'%(
    np.linalg.norm(e15-e15.conj().T),np.linalg.norm(e15@e15-e15),
    np.trace(e15).real,np.linalg.matrix_rank(e15,tol=1e-8)))
wv,Vv=np.linalg.eigh((e15+e15.conj().T)/2)
Q15=Vv[:,wv>0.5]
print('Q15',Q15.shape,'orth %.1e'%np.linalg.norm(Q15.conj().T@Q15-np.eye(Q15.shape[1])))
# joint local-component weights
I16=np.eye(16)
print('joint weights W[q1,q2] = Tr(Q^dag (e_q1 (x) e_q2) Q):')
Wm=np.zeros((mZ,mZ))
for q1 in range(mZ):
    e1=loc_comps[q1][3]
    for q2 in range(mZ):
        e2=loc_comps[q2][3]
        P=np.kron(e1,e2)
        Wm[q1,q2]=float(np.real(np.trace(Q15.conj().T@(P@Q15))))
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print('component order:',[names[q] for q in range(mZ)])
print(Wm)
# also row/col marginals
print('site1 marginals:',{names[q]:round(float(Wm[q].sum()),4) for q in range(mZ)})
print('site2 marginals:',{names[q]:round(float(Wm[:,q].sum()),4) for q in range(mZ)})

# ---------------- model test ----------------
# local bases
def rb(e,tol=1e-8):
    w,V=np.linalg.eigh((e+e.conj().T)/2); return V[:,w>0.5]
eM3=loc_comps[4][3]; eM2=loc_comps[3][3]
U3=rb(eM3); U2=rb(eM2)
print('U3',U3.shape,'U2',U2.shape)
B3=np.array([U3.conj().T@L[t]@U3 for t in range(16)])   # 16x3x3
A2=np.array([U2.conj().T@L[t]@U2 for t in range(16)])   # 16x4x4
print('B3 herr %.1e  A2 herr %.1e'%(max(np.linalg.norm(B3[t]-B3[t].conj().T) for t in range(16)),
                                   max(np.linalg.norm(A2[t]-A2[t].conj().T) for t in range(16))))
# check the local M2 component acts as I_V2 (x) B on the 4-dim isotypic space:
# the commutant of {A2[t]} must be End(V2) (dim 4), equivalently every A2[t]
# commutes with the rank-2 spectral projectors of a generic combination.
Alist=[A2[t] for t in range(16)]
rows=[]
for t in range(16):
    rows.append(np.kron(np.eye(4),Alist[t])-np.kron(Alist[t].T,np.eye(4)))
Xc=np.array(rows)
Uc2,Sc2,Vhc2=np.linalg.svd(Xc)
cdim=int(np.sum(Sc2>1e-9)); print('commutant dim of {A2[t]} =',16-cdim,'(expect 4)')
rng=np.random.default_rng(7)
for trial in range(50):
    c=rng.standard_normal(16); Ac=np.einsum('t,tij->ij',c,A2)
    w,Vc=np.linalg.eigh((Ac+Ac.conj().T)/2)
    if np.min(np.abs(np.subtract.outer(w,w)+np.eye(4)))>1e-2: break
print('generic A(c) eigenvalues',np.round(w,6))
order=np.argsort(w); w=w[order]; Vc=Vc[:,order]
groups=[]; i=0
while i<4:
    j=i
    while j+1<4 and abs(w[j+1]-w[i])<1e-6: j+=1
    groups.append(Vc[:,i:j+1]); i=j+1
print('eigenvalue groups sizes',[g.shape[1] for g in groups],'vals',[round(float(w[g.shape[1]//2]),6) for g in groups])
P=[g@g.conj().T for g in groups]
B2=np.zeros((16,2,2))
for t in range(16):
    for a in range(2):
        for b in range(2):
            B2[t,a,b]=0.5*np.real(np.trace(P[a]@A2[t]@P[b]))
print('B2 herr %.1e'%max(np.linalg.norm(B2[t]-B2[t].conj().T) for t in range(16)))
# if the commutant above is 4, double commutant gives span{A_t} = I_V2 (x) M_2(W2),
# i.e. A2[t] = I (x) B2[t] in the V2 (x) W2 splitting; B2 is the 2x2 block.

def modelX(t,u):
    if t==u: return np.kron(B3[t],B2[t])
    return np.kron(B3[t],B2[u])+np.kron(B3[u],B2[t])
I4=np.eye(4)
print('key        eig(C_j) (4-fold)                          eig(model (x) I4)              match')
sel=[(0,t) for t in range(16)]+[(t,t) for t in range(16)]+[(1,4),(2,7),(3,10),(5,12),(6,15),(9,14),(11,13)]
worst=0.0
for k in sel:
    j=keys.index(k)
    C=Q15.conj().T@Eorb[j]@Q15
    e1=np.sort(np.linalg.eigvalsh((C+C.conj().T)/2))
    X=modelX(*k); e2=np.sort(np.linalg.eigvalsh((X+X.conj().T)/2))
    e2r=np.repeat(e2,4)
    # note X may be non-Hermitian; use eigenvalues with multiplicities via eigvals
    e1c=np.sort_complex(np.linalg.eigvals(C))
    e2c=np.sort_complex(np.repeat(np.linalg.eigvals(X),4))
    err=float(np.max(np.abs(e1c-e2c)))
    worst=max(worst,err)
    if k[0]==0 or k in [(1,4),(2,7),(3,10),(5,12),(6,15),(9,14),(11,13)]:
        print(k,'max|eig diff| %.3e'%err)
print('WORST eigenvalue-multiset error over %d keys: %.3e'%(len(sel),worst))
