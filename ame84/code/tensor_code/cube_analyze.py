import numpy as np
from itertools import combinations
T=np.load('D:/lefttosolve/agents/tensor_code/cube_best.npy').reshape((4,)*8)
subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
I=np.eye(256)/256
ds=[]
for S in subs:
    cc=[k for k in range(8) if k not in S]
    M=np.transpose(T,list(S)+cc).reshape(256,256)
    rho=M@M.conj().T
    d=float(np.linalg.norm(rho-I)**2)
    ev=np.linalg.eigvalsh(rho)
    rank=int((ev>1e-9).sum())
    ds.append((d,S,rank,ev.max()))
ds.sort(reverse=True)
for d,S,r,mx in ds:
    print('S',S,'dev %.5f (x256 %.2f) rank %d maxev %.5f'%(d,d*256,r,mx))
