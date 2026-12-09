"""n=3 (2,1) formula test setup.

Builds:
 - local L_t, e3 (M3 component, rank 3), e2 (M2 component, rank 4), U3, U2
 - local M2 alignment: A2[t] = U2^dag L_t U2 = I2 (x) M2[t] after O2
 - explicit Sym2 / Lambda2 isotypic bases Q72 (4096x72), Q36 (4096x36):
   coset i = site i is the M2 site; the two M3 sites carry Sym2/Alt2 of U3 (x) U3;
   the 24 (resp 12) vectors per coset are ordered (pair (a<=b), c=0..3) with the
   pair index major and c (the U2 basis index) minor.
 - direct compression Q^dag (L_a (x) L_b (x) L_c) Q via tensor contractions
Timing test on a few ordered triples.
"""
import numpy as np, itertools, time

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
eM3=[eq for q,tr,dim,eq in loc if dim==9][0]
eM2=[eq for q,tr,dim,eq in loc if dim==4][0]
def rb(e,tol=1e-8):
    w,Vv=np.linalg.eigh((e+e.conj().T)/2); return Vv[:,w>0.5]
U3=rb(eM3).real; U2=rb(eM2).real
B3=np.array([U3.T@L[t]@U3 for t in range(16)])
A2=np.array([U2.T@L[t]@U2 for t in range(16)])
# local M2 alignment
rng=np.random.default_rng(21)
for trial in range(100):
    c=rng.standard_normal(16); Ac=np.einsum('t,tij->ij',c,A2)
    ev=np.linalg.eigvals(Ac)
    if np.min(np.abs(np.subtract.outer(ev,ev)+np.eye(4)))>1e-2: break
evr=np.round(ev,6); uniq=[]
for z in evr:
    if not any(abs(z-u)<1e-5 for u in uniq): uniq.append(z)
P1=np.real((Ac-uniq[1]*np.eye(4))/(uniq[0]-uniq[1])); P2=np.eye(4)-P1
def rb2(P):
    w,Vv=np.linalg.eigh((P+P.T)/2); return Vv[:,w>0.5]
Q1=rb2(P1); Q2=rb2(P2); Qb=np.hstack([Q1,Q2])
for trial2 in range(100):
    c2=rng.standard_normal(16); Ac2=np.einsum('t,tij->ij',c2,A2)
    a12=(Qb.T@Ac2@Qb)[:2,2:]
    if np.linalg.norm(a12)>0.1: break
U_,s_,Vt_=np.linalg.svd(a12); W=U_@Vt_
O2=np.real(np.hstack([Q1,Q2@W.T]))
A2a=np.array([O2.T@A2[t]@O2 for t in range(16)])
M2=np.zeros((16,2,2)); err=0.0
for t in range(16):
    M2[t]=A2a[t][::2,::2]
    err=max(err,np.linalg.norm(A2a[t]-np.kron(M2[t],np.eye(2))))
print('M2 alignment residual %.2e'%err)

# explicit isotypic bases
def sym_pairs():
    return [(a,b) for a in range(3) for b in range(a,3)]
pairs=sym_pairs()
def build_Q(alt=False):
    cols=[]
    for i in range(3):              # M2 site
        others=[s for s in range(3) if s!=i]
        j,k=others                    # M3 sites, j<k
        for (a,b) in pairs:
            for c in range(4):
                v=np.zeros((16,16,16))
                if a<b:
                    vec=(np.einsum('x,y->xy',U3[:,a],U3[:,b])+np.einsum('x,y->xy',U3[:,b],U3[:,a]))/np.sqrt(2)
                else:
                    vec=np.einsum('x,y->xy',U3[:,a],U3[:,a])
                if alt:
                    if a==b: continue
                    vec=(np.einsum('x,y->xy',U3[:,a],U3[:,b])-np.einsum('x,y->xy',U3[:,b],U3[:,a]))/np.sqrt(2)
                T=np.zeros((16,16,16))
                # put vec at sites j,k ; u2_c at site i
                if (j,k)==(0,1): T[:,:, :]=np.einsum('xy,z->xyz',vec,U2[:,c])
                elif (j,k)==(0,2): T[:,:,:]=np.einsum('xz,y->xyz',vec,U2[:,c])
                else: T[:,:,:]=np.einsum('yz,x->xyz',vec,U2[:,c])
                cols.append(T.ravel())
    return np.array(cols).T
Q72=build_Q(False)
cols=[];
# antisym: 12 per coset, pairs a<b
acols=[]
for i in range(3):
    others=[s for s in range(3) if s!=i]; j,k=others
    for a in range(3):
        for b in range(a+1,3):
            for c in range(4):
                vec=(np.einsum('x,y->xy',U3[:,a],U3[:,b])-np.einsum('x,y->xy',U3[:,b],U3[:,a]))/np.sqrt(2)
                if (j,k)==(0,1): T=np.einsum('xy,z->xyz',vec,U2[:,c])
                elif (j,k)==(0,2): T=np.einsum('xz,y->xyz',vec,U2[:,c])
                else: T=np.einsum('yz,x->xyz',vec,U2[:,c])
                acols.append(T.ravel())
Q36=np.array(acols).T
print('Q72',Q72.shape,'orth %.1e'%np.linalg.norm(Q72.T@Q72-np.eye(72)))
print('Q36',Q36.shape,'orth %.1e'%np.linalg.norm(Q36.T@Q36-np.eye(36)))
print('cross %.1e'%np.linalg.norm(Q72.T@Q36))
np.save('n3_Q72_explicit.npy',Q72); np.save('n3_Q36_explicit.npy',Q36)
np.save('n3_B3.npy',B3); np.save('n3_A2.npy',A2); np.save('n3_A2a.npy',A2a); np.save('n3_M2.npy',M2)
np.save('n3_U3.npy',U3); np.save('n3_U2.npy',U2); np.save('n3_O2.npy',O2)
np.save('n3_L.npy',L)
# timing test of direct compression
R=Q72.shape[1]
def compress(Q,a,b,c):
    R=Q.shape[1]
    Qr=Q.reshape(16,16,16,R)
    W=np.einsum('xy,yzuv->xzuv',L[a],Qr,optimize=True)
    W=np.einsum('zy,xyuv->xzuv',L[b],W,optimize=True)
    W=np.einsum('wu,xzuv->xzwv',L[c],W,optimize=True)
    Wf=W.reshape(4096,R)
    return Q.T@Wf
t0=time.time()
for _ in range(5):
    M=compress(Q72,0,1,2)
print('5 compressions Q72: %.2f s; shape'%(time.time()-t0),M.shape)
t0=time.time()
M36=compress(Q36,0,1,2)
print('1 compression Q36: %.2f s'%(time.time()-t0))
print('sample norm %.3e'%np.linalg.norm(M))
