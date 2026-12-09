"""Stage 9(a) first piece: local Sp(2,Z4) orbital algebra and its Wedderburn
decomposition A_1 = Comm_Sp(C^16) = M_3 + M_2 + C + C + C.

Builds the 16 orbital sums L_t (orbits of Sp on pairs of the 16 Weyl labels),
verifies the 16-dimensional algebra closes, computes the center and its
minimal central idempotents, and checks the component dimensions 9,4,1,1,1.
These are the local block coordinates that feed the global Sym^7 construction.
"""
import numpy as np, itertools

# Sp(2,Z4) as permutations of the 16 labels
def det(A): return (A[0][0]*A[1][1]-A[0][1]*A[1][0])%4
def mm(A,B): return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(2))%4 for j in range(2)) for i in range(2))
J=((0,1),(3,0))
def is_sp(A):
    AT=tuple(zip(*A)); return mm(mm(AT,J),A)==tuple(tuple(x%4 for x in r) for r in J)
labels=[(a,b) for a in range(4) for b in range(4)]
idx={l:i for i,l in enumerate(labels)}
Sp=[]
for a,b,c,d in itertools.product(range(4),repeat=4):
    A=((a,b),(c,d))
    if det(A)%2==1 and is_sp(A): Sp.append(A)
def act(A,v): return ((A[0][0]*v[0]+A[0][1]*v[1])%4,(A[1][0]*v[0]+A[1][1]*v[1])%4)
print('|Sp| =',len(Sp))
# orbits on pairs
seen=set(); orbits=[]
for a in labels:
    for b in labels:
        if (a,b) in seen: continue
        orb=set()
        for A in Sp: orb.add((act(A,a),act(A,b)))
        seen|=orb; orbits.append(sorted(orb))
print('number of local pair orbits:',len(orbits),' sizes:',sorted(len(o) for o in orbits))
# orbital matrices L_t
L=[]
for orb in orbits:
    M=np.zeros((16,16),dtype=complex)
    for (a,b) in orb: M[idx[a],idx[b]]+=1
    L.append(M)
B=np.array([l.ravel() for l in L])  # 16 x 256
# structure constants L_t L_u = sum_v C[t,u,v] L_v
Cst=np.zeros((16,16,16),dtype=complex)
resid=0.0
Bt_pinv=np.linalg.pinv(B.T)
for t in range(16):
    for u in range(16):
        M=(L[t]@L[u]).ravel()
        c=Bt_pinv@M
        Cst[t,u,:]=c
        resid=max(resid,np.linalg.norm(B.T@c-M))
print('closure residual:',resid)
print('algebra dimension:',np.linalg.matrix_rank(B))
# identity
c_id=Bt_pinv@np.eye(16).ravel()
I16=sum(c_id[t]*L[t] for t in range(16))
print('identity reconstruction residual:',np.linalg.norm(I16-np.eye(16)))
# center: [X,L_u]=0 with X=sum_t z_t L_t; unknowns z in C^16
cols=[]
for t in range(16):
    col=[]
    for u in range(16):
        col.append((L[t]@L[u]-L[u]@L[t]).ravel())
    cols.append(np.concatenate(col))
Mcenter=np.array(cols).T  # (16*256, 16)
print('center linear system shape:',Mcenter.shape)
U,S,Vh=np.linalg.svd(Mcenter)
tol=1e-9; rank=int(np.sum(S>tol))
Zbasis=Vh[rank:].conj().T  # 16 x m
m=Zbasis.shape[1]
print('center dimension:',m)
Zmat=[sum(Zbasis[t,k]*L[t] for t in range(16)) for k in range(m)]
# verify centrality
print('centrality residual:',max(np.linalg.norm(Zmat[k]@L[t]-L[t]@Zmat[k]) for k in range(m) for t in range(16)))
# multiplication table of the center in its orthonormal basis
Cz=np.zeros((m,m,m),dtype=complex)
for i in range(m):
    for j in range(m):
        full=Bt_pinv@(Zmat[i]@Zmat[j]).ravel()
        Cz[i,j]=Zbasis.conj().T@full
print('center mult closure residual:',max(np.linalg.norm(sum(Cz[i,j,k]*Zmat[k] for k in range(m))-Zmat[i]@Zmat[j]) for i in range(m) for j in range(m)))
# identity coordinates in the center basis
full_id=Bt_pinv@np.eye(16).ravel()
e_id=Zbasis.conj().T@full_id
# generic element of center, multiplication operator
rng=np.random.default_rng(0)
z=rng.standard_normal(m)
Lz=np.einsum('k,kji->ij',z,Cz)  # multiplication by z on the center (Lz[i,j]=sum_k z_k Cz[k,j,i])
w,V=np.linalg.eig(Lz)
idem=[]
for q in range(m):
    # spectral projector = product_{r!=q} (z - w_r)/(w_q - w_r)
    # P_q = prod_{r!=q} (Mz - w_r I)/(w_q - w_r) as a multiplication operator on the center
    P=np.eye(m,dtype=complex)
    for r in range(m):
        if r==q: continue
        P=P@(Lz - w[r]*np.eye(m))/(w[q]-w[r])
    idem.append(P@np.eye(m)[:,q] if False else P)
# each spectral projector P_q is a matrix acting on the center coords; the idempotent element
# has coordinates e_q = P_q applied to the identity element coordinates.
# identity of the center algebra: solve sum e_i = 1_A; easier: e_q = P_q @ e_id where e_id are coords of I16
E=[]
for q in range(m):
    eq=idem[q]@e_id
    full=Zbasis@eq
    E.append(sum(full[t]*L[t] for t in range(16)))
print('idempotents:')
for q in range(m):
    eq=E[q]
    print('  e_%d: rank(trace)=%.6f  ||e^2-e||=%.2e  centrality=%.2e'%(
        q, np.trace(eq).real, np.linalg.norm(eq@eq-eq),
        max(np.linalg.norm(eq@L[t]-L[t]@eq) for t in range(16))))
print('sum idempotents - I16:',np.linalg.norm(sum(E)-np.eye(16)))
for q in range(m):
    # component dimension: rank of the algebra e_q A_1 e_q (viewed as a subspace of the 16-dim algebra)
    # elements e_q L_t e_q, find span dimension
    mats=[E[q]@L[t]@E[q] for t in range(16)]
    # flatten as elements of the algebra via basis B
    coords=[Bt_pinv@m.ravel() for m in mats]
    comp_dim=np.linalg.matrix_rank(np.array(coords).T)
    print('  component %d: algebra dim=%d'%(q,comp_dim))
