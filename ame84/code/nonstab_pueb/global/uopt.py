"""Fixed-subspace U(64) objective and validation on the near-solution's V_S.

Given a rank-64 4-uniform projector P = W W^dag (W 1024x64 isometry), the 8-party
state is M = W U^T / 8 (U in U(64) acting on the 3-party ancilla).
The 5 inside-S cuts are automatic; the 30 mixed cuts are the objective.
"""
import numpy as np, torch
from itertools import combinations
torch.set_default_dtype(torch.float64)

subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
S5=(0,1,2,3,5); comp=[k for k in range(8) if k not in S5]
def classify(T):
    Tc=tuple(sorted(set(range(8))-set(T)))
    return 'inside' if (set(T)<=set(S5) or set(Tc)<=set(S5)) else 'mixed'
mixed=[T for T in subs if classify(T)=='mixed']
print('mixed cuts:',len(mixed))

A=np.load(r'D:/lefttosolve/oma-research/sparse1024.npy').reshape((4,)*8); A=A/np.linalg.norm(A)
Mns=A.transpose(list(S5)+comp).reshape(1024,64)
Pns=64.0*(Mns@Mns.conj().T)   # rank-64 projector
w,V=np.linalg.eigh(Pns); W=V[:,np.argsort(w)[-64:]]   # 1024x64 isometry
print('W isometry dev:',np.linalg.norm(W.conj().T@W-np.eye(64)))
# recover near-solution ancilla unitary: Mns = W U^T /8
U_T=8.0*(W.conj().T@Mns)   # 64x64
Uns=U_T.T
print('Uns unitary dev:',np.linalg.norm(Uns.conj().T@Uns-np.eye(64)))
I256=torch.eye(256,dtype=torch.complex128)/256
Wt=torch.tensor(W,dtype=torch.complex128)

pos={p:i for i,p in enumerate(list(S5)+comp)}
def loss30(Ut):
    M=Wt@Ut.T/8.0
    T=M.reshape(4,4,4,4,4,4,4,4)
    L=torch.tensor(0.0,dtype=torch.float64)
    for cut in mixed:
        perm=[pos[p] for p in cut]+[pos[p] for p in range(8) if p not in cut]
        A=T.permute(perm).reshape(256,256)
        rho=A@A.conj().T
        L=L+((rho-I256).abs()**2).sum()
    return L

with torch.no_grad():
    for name,U in [('U_NS',Uns),('U=I',np.eye(64)),('U=Haar',np.linalg.qr(np.random.default_rng(0).standard_normal((64,64))+1j*np.random.default_rng(1).standard_normal((64,64)))[0])]:
        Ut=torch.tensor(U,dtype=torch.complex128)
        print(name,'30-cut loss',float(loss30(Ut))*256,'/256')
