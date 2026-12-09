"""Verify T (P_j (x) I4) = C_j T for all 136 n=2 orbitals, where
P_j is the tensor prediction for the orbital key (t,u), C_j = Q^dag E_j Q,
and T is the saved global intertwiner (first null vector).
"""
import numpy as np
import stage9_n2_embedding as emb
Ecoef=np.load('gt_center_idem.npy'); T=np.load('gt_n2_global_intertwiner.npy')
Eorb=emb.Eorb; keys=emb.keys; B3=emb.B3; B2=emb.BtM2
q=15; d=4
e15=np.einsum('i,ijk->jk',Ecoef[q],Eorb)
U,S,Vh=np.linalg.svd(e15)
r=int(np.sum(S>1e-6)); Q=U[:,:r]
I4=np.eye(d)
worst=0.0; wj=None; fails=0
for j,k in enumerate(keys):
    t,u=k
    if t!=u:
        P=np.kron(B3[t],B2[u])+np.kron(B3[u],B2[t])   # assembly normalization (fac=2*0.5=1)
    else:
        P=np.kron(B3[t],B2[u])                         # t=u: single product
    E=np.kron(P,I4)
    C=Q.conj().T@Eorb[j]@Q
    res=np.linalg.norm(T@E-C@T)/max(np.linalg.norm(T@E),1e-12)
    if res>1e-4: fails+=1
    if res>worst: worst=res; wj=k
print('orbitals checked:',len(keys))
print('failures (>1e-4):',fails)
print('worst relative residual: %.3e at key'%worst, wj)
