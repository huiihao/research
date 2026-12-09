"""Decisive test: is there a single 24x24 intertwiner T with T E_t = C_t T
for all local types t, where C_t = Q^dag (L_t (x) I + I (x) L_t) Q is the
physical q15 compression and E_t = (B3[t] (x) I_2 + I_3 (x) B2[t]) (x) I_4
is the tensor prediction (d=4)?  If yes and T = S (x) I_4, the connecting map
is the 6x6 gauge S; if the nullspace is empty, the mixing is not a gauge.
"""
import numpy as np
import stage9_n2_embedding as emb
Ecoef=np.load('gt_center_idem.npy')
Eorb=emb.Eorb; L=emb.L; B3=emb.B3; B2=emb.BtM2
q=15; d=4
e15=np.einsum('i,ijk->jk',Ecoef[q],Eorb)
U,S,Vh=np.linalg.svd(e15)
r=int(np.sum(S>1e-6)); Q=U[:,:r]
print('isotypic rank',r)
I16=np.eye(16); I2=np.eye(2); I3=np.eye(3); I4=np.eye(4)
rows=[]
for t in range(16):
    Mt=np.kron(L[t],I16)+np.kron(I16,L[t])
    Ct=Q.conj().T@Mt@Q
    Et=np.kron(np.kron(B3[t],I2)+np.kron(I3,B2[t]),I4)
    # (Et^T (x) I - I (x) Ct) vec(T)=0
    A=np.kron(Et.T,np.eye(r))-np.kron(np.eye(r),Ct)
    rows.append(A)
A=np.vstack(rows)
Ua,Sa,Vha=np.linalg.svd(A,full_matrices=False)
rank=int(np.sum(Sa>1e-6)); null=Vha[rank:].conj().T
print('system',A.shape,'rank',rank,'nullity',null.shape[1])
if null.shape[1]>0:
    T=null[:,0].reshape((r,r))
    print('T condition number',np.linalg.cond(T))
    # test whether T = S (x) I4
    # reshape T as (6,4,6,4) and check the (4,4) structure
    Tt=T.reshape(6,4,6,4)
    # average over the d=4 indices: S[a,b] = (1/4) sum_k T[a,k,b,k]
    Smat=np.einsum('akbk->ab',Tt)/4.0
    err=np.linalg.norm(T-np.kron(Smat,I4))
    print('||T - S (x) I4|| / ||T|| =',err/np.linalg.norm(T))
    np.save('gt_n2_global_intertwiner.npy',T)
    print('saved gt_n2_global_intertwiner.npy')
