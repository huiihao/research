import numpy as np
def gadd(a,b): return a^b
mul=[[0]*4 for _ in range(4)]
log={1:0,2:1,3:2}; pw={0:1,1:2,2:3}
for a in range(4):
    for b in range(4):
        mul[a][b]=0 if (a==0 or b==0) else pw[(log[a]+log[b])%3]
psi=np.zeros((4,)*4,dtype=complex)
for x in range(4):
    for y in range(4):
        psi[x,y,gadd(x,y),gadd(x,mul[2][y])]=0.25
psi8=np.kron(psi.reshape(-1),psi.reshape(-1)).reshape((4,)*8)
U=np.load('D:/lefttosolve/oma-research/ame8_Us_best2.npy')
def apply_pairs(state,Us,perm,inv):
    T=state.reshape((4,)*8); Tp=T.transpose(perm).reshape(16,16,16,16)
    for ax in range(4):
        Tp=np.moveaxis(Tp,ax,0); M=Us[ax]@Tp.reshape(16,-1); Tp=M.reshape((16,)*4); Tp=np.moveaxis(Tp,0,ax)
    return Tp.reshape((4,)*8).transpose(inv).reshape(-1)
s=apply_pairs(psi8,U,(0,4,1,5,2,6,3,7),(0,2,4,6,1,3,5,7))
for S in [(0,2,3,5),(1,4,6,7),(0,1,2,3),(0,2,4,6)]:
    comp=[i for i in range(8) if i not in S]
    T2=s.reshape((4,)*8).transpose(list(S)+comp).reshape(256,-1)
    A=T2  # 256x256 flattening
    sv=np.linalg.svd(A,compute_uv=False)
    rho=A@A.conj().T
    ev=np.linalg.eigvalsh(rho)
    print('S',S,'min sv',sv.min(),'max sv',sv.max(),'rank@1e-10',int((sv>1e-10).sum()),'num sv>1e-6',int((sv>1e-6).sum()))
    print('  eigenvalues min/max',ev.min(),ev.max(),'trace',ev.sum(),'deviation',np.linalg.norm(rho-np.eye(256)/256)**2)
    print('  smallest eigs',ev[:5])
