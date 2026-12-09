"""Build and verify the ten-qubit stabilizer 4-uniform rank-64 anchor P_stab
(from mult_unitary/counterexample_V.py), save P and an isometry W.
"""
import numpy as np
import proj

gens=[(292,363),(802,143),(139,761),(90,1006)]
NQ=10; DIM=1<<NQ; IDX=np.arange(DIM)
PC=np.array([bin(i).count("1") for i in range(DIM)],dtype=np.int64)
def mul(g1,g2):
    x1,z1,p1=g1; x2,z2,p2=g2
    return (x1^x2,z1^z2,p1*p2*((-1)**((z1&x2).bit_count()%2)))
group=[(0,0,1.0)]
for x,z in gens:
    g=(x,z,1j**((x&z).bit_count()%4)); group=group+[mul(h,g) for h in group]
P=np.zeros((DIM,DIM),dtype=complex)
for (x,z,p) in group:
    sign=np.where((PC[IDX&z]&1)==0,1.0,-1.0)*p
    P[IDX, IDX^x]+=sign
P/=16.0
print('group',len(group),'trace',np.trace(P).real,'rank',np.linalg.matrix_rank(P,tol=1e-8),
      'projdev',np.linalg.norm(P@P-P),'herm',np.linalg.norm(P-P.conj().T))
print('exact 4-uniform constraint loss (weight-5 filter):',proj.constraint_loss(P))
# direct 4-marginal deviations of P/64
rho=(P/64.0).reshape((4,)*10); s=0.0; mx=0.0
for k in range(5):
    rest=[i for i in range(5) if i!=k]
    Q=rho.transpose(*rest,k,*[5+i for i in rest],5+k).reshape(256,4,256,4)
    m=np.einsum('arbr->ab',Q)
    d=float(np.linalg.norm(m-np.eye(256)/256)); s+=d*d; mx=max(mx,d)
print('direct 4-marginal sum squared:',s,' max dev:',mx)
w,V=np.linalg.eigh(P); W=V[:,np.argsort(w)[-64:]]
print('W isometry dev:',np.linalg.norm(W.conj().T@W-np.eye(64)))
np.save('P_stab.npy',P); np.save('W_stab.npy',W)
# 2-marginal spectra invariants
def inv(P):
    rho=(P/64.0).reshape((4,)*10); out=[]
    for i in range(5):
        for j in range(i+1,5):
            keep=[i,j]; rest=[k for k in range(5) if k not in keep]
            axes=keep+rest+[5+k for k in keep]+[5+r for r in rest]
            Q=rho.transpose(*axes).reshape(16,64,16,64)
            m=np.einsum('arbr->ab',Q)
            out.append(np.linalg.eigvalsh((m+m.conj().T)/2))
    return np.array(out)
np.save('inv_stab.npy',inv(P))
print('saved P_stab.npy W_stab.npy inv_stab.npy')
