"""Recompute the pair blocks in a K-orthonormal left-ideal basis,
K = diag(orbit sizes) (the orbital trace Gram: Tr(E_i^dag E_j)=|orbit_i| delta_ij).

B_K[a,b] = <W_a, X W_b>_K = sum_k conj(W[a,k]) K_k p_b[k],
with W_o = G^{-1/2} W, G = W K W^dag.
Tests the trace relation tr(B_K(M0)) = trace(e_q M0)/d.
"""
import numpy as np, itertools
from collections import defaultdict
t0=0
Cst=np.load('gt_Cst.npy'); Ecoef=np.load('gt_center_idem.npy'); O=Cst.shape[0]
# orbit sizes (same sorted keys as gt_Cst)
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
sizes=np.array([len(groups[k]) for k in keys],dtype=float)
K=np.diag(sizes)

def blocks_K(W):
    # W: m x O, rows; orthonormalize under K
    G=W@K@W.conj().T
    ev,U=np.linalg.eigh((G+G.conj().T)/2)
    Gm=U@np.diag(ev**-0.5)@U.conj().T
    Wo=Gm@W
    m=Wo.shape[0]
    B=np.zeros((O,m,m),dtype=complex)
    for j in range(O):
        p=np.einsum('bl,lk->bk',Wo,Cst[j])
        B[j]=(Wo.conj()*sizes)@p.T
    return Wo,B,G

# trace test: tr(B(M0)) vs trace(e_q M0)/d; use the trace form T=Tr(E_iE_j)
trE=np.array([sum(1 for (ia,ib) in groups[k] if ia==ib) for k in keys],dtype=float)
Tform=np.einsum('ijk,k->ij',Cst,trE)
rng=np.random.default_rng(1); m0=rng.standard_normal(O)
for (qa,qb,dd) in [(1,2,18),(5,6,9),(9,10,6),(11,12,12)]:
    d=np.load('gt_n2_pair_%d_%d.npz'%(qa,qb)); Wa=d['Wa']
    Wo,B,G=blocks_K(Wa)
    ta=Ecoef[qa]@Tform@m0
    trB=np.trace(np.einsum('j,jab->ab',m0,B))
    # also verify K-orthonormality and ideal invariance under K
    gerr=np.linalg.norm(Wo@K@Wo.conj().T-np.eye(Wo.shape[0]))
    worst=0.0
    for j in range(O):
        p=np.einsum('bl,lk->bk',Wo,Cst[j])
        proj=(p@K@Wo.conj().T)@Wo  # K-projection onto Wo
        worst=max(worst,np.linalg.norm(p-proj))
    print('pair',qa,qb,'m',Wo.shape[0],'KGram %.1e'%gerr,'Kideal %.2e'%worst,
          'ta/(d trB)',np.round(ta/(dd*trB),4))
    np.savez('gt_n2_pairK_%d_%d.npz'%(qa,qb),Wo=Wo,B=B)
