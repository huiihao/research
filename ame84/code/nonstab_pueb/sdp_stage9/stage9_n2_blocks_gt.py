"""Ground-truth block matrices for the n=2 component q15 (S2M3_2, m=6).

Left-ideal method in the regular representation:
 - basis Bc (m^2 x 136) of the component algebra (rows orthonormal);
 - component multiplication table mst[a,b,c];
 - generic element, spectral projector -> minimal idempotent f;
 - left ideal W = span{Bc_a f} in the 136-dim E space, dim m;
 - block of an element q: B = W p^T with p[b,k]=sum_{i,l} q_i W[b,l] Cst[i,l,k].
Verifies B(E_j E_k) = sum_q Cst[j,k,q] B(E_q).
"""
import numpy as np, itertools, time
from collections import defaultdict
import scipy.sparse as sp
t0=time.time()
Cst=np.load('gt_Cst.npy'); Zb=np.load('gt_Zb.npy')
Ecoef=np.load('gt_center_idem.npy')   # accurate idempotents (algebra residual 3e-15)
O=Cst.shape[0]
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
E=[sp.lil_matrix((256,256)) for _ in range(O)]
for oi,k in enumerate(keys):
    for (ia,ib) in groups[k]: E[oi][ia,ib]=1.0
E=[e.tocsr() for e in E]
Bmat=np.array([e.toarray().ravel() for e in E])
cid,_,_,_=np.linalg.lstsq(Bmat.T,np.eye(256).ravel(),rcond=None)

# recompute traces and component dimensions from the accurate idempotents
traces=[]; dims=[]
for q in range(17):
    eqq=sum(Ecoef[q,i]*E[i] for i in range(O)).toarray()
    traces.append(float(np.trace(eqq).real))
    mats=np.array([(eqq@E[i].toarray()@eqq).ravel() for i in range(O)]).T
    dims.append(int(np.linalg.matrix_rank(mats,tol=1e-6)))
print('component dims/traces:',list(zip(dims,[round(t,4) for t in traces])),flush=True)
cand=[q for q in range(17) if dims[q]==36]
cand.sort(key=lambda q: abs(traces[q]-6.0))
q=cand[0]
print('component q=',q,'dim',dims[q],'trace',traces[q],flush=True)
eq=sum(Ecoef[q,i]*E[i] for i in range(O)).toarray()
coords=[]
for i in range(O):
    M=eq@E[i].toarray()@eq
    coords.append(np.linalg.lstsq(Bmat.T,M.ravel(),rcond=None)[0])
coords=np.array(coords)
U,S,Vh=np.linalg.svd(coords,full_matrices=False)
m2=int(np.sum(S>1e-6)); m=int(round(m2**0.5))
print('algebra dim',m2,'m',m,flush=True)
Bc=Vh[:m2]  # m2 x 136
mst=np.einsum('ai,bj,ijk->abk',Bc,Bc,Cst)
mst=np.einsum('abk,ck->abc',mst,Bc)
beta=Bc@Ecoef[q]   # identity of the component is e_q, not the global identity
def distinct_clusters(w,tol=1e-6):
    used=[False]*len(w); reps=[]
    for i in range(len(w)):
        if used[i]: continue
        grp=[j for j in range(len(w)) if abs(w[j]-w[i])<tol]
        for j in grp: used[j]=True
        reps.append(np.mean(w[grp]))
    return np.array(reps)

rng=np.random.default_rng(0)
best=None
for trial in range(40):
    r=rng.standard_normal(m2)
    L=np.einsum('c,cba->ab',r,mst)
    w=np.linalg.eigvals(L)
    reps=distinct_clusters(w)
    if len(reps)<2:
        sep=0.0
    else:
        d=np.abs(np.subtract.outer(reps,reps))+np.eye(len(reps))
        sep=float(np.min(d))
    if best is None or sep>best[0]:
        best=(sep,r,L,reps)
sep,r,L,reps=best
print('best distinct-eigenvalue separation',sep,' clusters',len(reps),flush=True)
Pq_=np.eye(m2,dtype=complex)
for mu in reps:
    if abs(mu-reps[0])<1e-9: continue
    Pq_=Pq_@(L-mu*np.eye(m2))/(reps[0]-mu)
f=Pq_@beta
fres=np.linalg.norm(np.einsum('a,b,abc->c',f,f,mst)-f)
print('idempotent residual',fres,flush=True)
# left ideal in the full E space: Bc_a f = sum_b f_b Bc_a Bc_b = sum_{b,c} f_b mst[a,b,c] Bc_c
v_bc=np.einsum('b,abc->ac',f,mst)
v_full=np.einsum('ac,ck->ak',v_bc,Bc)      # in E coordinates (m2 x 136)
U2,S2,Vh2=np.linalg.svd(v_full,full_matrices=False)
dimideal=int(np.sum(S2>1e-6))
print('left ideal dim',dimideal,'expected',m,flush=True)
W=Vh2[:m]  # m x 136 orthonormal rows

def block_of_coeff(qcoef):
    # p[b,k]=sum_{i,l} q_i W[b,l] Cst[i,l,k]
    p=np.einsum('i,bl,ilk->bk',qcoef,W,Cst)
    return W.conj()@p.T   # Hermitian matrix elements

B_all=np.array([block_of_coeff(np.eye(O)[j]) for j in range(O)])  # O x m x m
# multiplicativity
maxerr=0.0; worst=None
for j in range(O):
    for k in range(O):
        Bl=np.einsum('q,qab->ab',Cst[j,k],B_all)
        e=np.linalg.norm(B_all[j]@B_all[k]-Bl)
        if e>maxerr: maxerr=e; worst=(j,k)
print('multiplicativity max error:',maxerr,'at',worst,flush=True)
sel=[0,1,2,16,7,10]
np.savez('gt_n2_block_q%d.npz'%q, W=W, B_all=B_all, sel=np.array(sel),
         traces=traces, dims=dims, Ecoef=Ecoef)
print('saved gt_n2_block_q%d.npz'%q,'time',round(time.time()-t0,1))
