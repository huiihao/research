"""Diagnose the q15 (M3M2) ground-truth block B15:
 (i) are its eigenvalues (with multiplicity d=4) contained in the actual 256
     spectrum of each orbital?
 (ii) fit B15[j] against kron(B3[t],B2[u]) and kron(B3[u],B2[t]) to identify
     the correct assembly formula.
Imports stage9_n2_embedding for B3, BtM2, keys, groups (it runs its main test).
"""
import numpy as np, itertools, sys
import stage9_n2_embedding as emb

d=np.load('gt_n2_blocks_realq.npz'); B15=d['B15']
keys=emb.keys; groups=emb.groups; O=len(keys)
B3=emb.B3; B2=emb.BtM2

# (i) eigenvalue containment
bad=0
for j,k in enumerate(keys):
    M=np.zeros((256,256))
    for (ia,ib) in groups[k]: M[ia,ib]=1.0
    wa=np.linalg.eigvals(M); wb=np.linalg.eigvals(B15[j])
    used=np.zeros(len(wa),bool); miss=0
    for z in wb:
        for rep in range(4):  # d=4 copies
            cand=np.where((~used)&(np.abs(wa-z)<1e-5))[0]
            if len(cand)==0: miss+=1
            else: used[cand[0]]=True
    if miss: bad+=1
print('orbitals with unmatched q15 eigenvalues (x4):',bad,'/',O)

# (ii) fit against the two Kronecker orderings
print('orbital  alpha        beta         residual')
for j,k in enumerate(keys[:12]):
    t,u=k
    C1=np.kron(B3[t],B2[u]); C2=np.kron(B3[u],B2[t])
    A=np.stack([C1.ravel(),C2.ravel()],axis=1)
    coef,res,rank,sv=np.linalg.lstsq(A,B15[j].ravel(),rcond=None)
    fit=(A@coef).reshape(6,6)
    r=np.linalg.norm(fit-B15[j])
    print(k, np.round(coef,4), '%.3e'%r)
