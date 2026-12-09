import torch, numpy as np, time, sys
from itertools import combinations
from scipy.linalg import logm
torch.set_default_dtype(torch.float64)
import ame_fullopt as A
subs=A.subs; I=torch.eye(256,dtype=torch.complex128)/256
# AME(4,4) block
mul=[[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]]
psi4=np.zeros((4,)*4,dtype=complex)
for x in range(4):
    for y in range(4): psi4[x,y,x^y,x^mul[2][y]]=0.25
psi8=np.kron(psi4.reshape(-1),psi4.reshape(-1)).reshape((4,)*8)
Astate=torch.tensor(A.build_near(),dtype=torch.complex128)
Ubest=np.load('D:/lefttosolve/oma-research/ame8_Us_best2.npy')
H0=np.stack([(-1j*logm(Ubest[i])) for i in range(4)])
H0=(H0+H0.conj().transpose(0,2,1))/2
perm_pairs=(0,4,1,5,2,6,3,7); inv_pairs=(0,2,4,6,1,3,5,7)
def apply_gates(state,Us):
    T=state.reshape((4,)*8).permute(perm_pairs).reshape(16,16,16,16)
    for ax in range(4):
        T=torch.moveaxis(T,ax,0); T=(Us[ax]@T.reshape(16,-1)).reshape((16,)*4); T=torch.moveaxis(T,0,ax)
    return T.reshape((4,)*8).permute(inv_pairs)
def build_B(params):
    Us=[torch.linalg.matrix_exp(1j*(p+p.conj().transpose(-1,-2))) for p in params]
    T=apply_gates(torch.tensor(psi8,dtype=torch.complex128),Us)
    return T
def devs(state):
    T=state.reshape((4,)*8); out=[]
    for S in subs:
        cc=[k for k in range(8) if k not in S]
        M=T.permute(*S,*cc).reshape(256,256); rho=M@M.conj().T
        out.append(((rho-I).abs()**2).sum())
    return torch.stack(out)
def run(P,iters=400,lr=0.01,seed=1,zinit=1.0,tag=''):
    torch.manual_seed(seed)
    Pi=tuple(int(x) for x in P)
    params=[torch.tensor(H0[i]/2,dtype=torch.complex128).clone().requires_grad_(True) for i in range(4)]
    z=torch.tensor([zinit,0.3],dtype=torch.float64,requires_grad=True)
    opt=torch.optim.Adam(params+[z],lr=lr)
    best=1e9; t0=time.time(); bz=None
    for it in range(iters):
        opt.zero_grad()
        B=build_B(params).permute(Pi)
        zz=torch.complex(z[0],z[1])
        psi=(Astate+zz*B)/torch.sqrt(1+zz.abs()**2)
        d=devs(psi); L=d.sum()
        L.backward(); opt.step()
        v=float(L.detach())
        if v<best: best=v; bz=complex(zz.detach().numpy())
        if it%50==0:
            print(f'[{tag}] it {it} L {v:.6f} ({v*256:.3f}/256) good {int((d.detach()<1e-9).sum())} best {best:.6f} z {zz.detach().numpy()} t {time.time()-t0:.1f}s',flush=True)
    print(f'[{tag}] DONE best {best:.8f} ({best*256:.4f}/256) z {bz}',flush=True)
if __name__=='__main__':
    rng=np.random.default_rng(5)
    perms=[tuple(rng.permutation(8)) for _ in range(int(sys.argv[1]) if len(sys.argv)>1 else 1)]
    for pi,P in enumerate(perms):
        run(P,iters=int(sys.argv[2]) if len(sys.argv)>2 else 400,lr=float(sys.argv[3]) if len(sys.argv)>3 else 0.01,seed=pi,tag=f'P{pi}')
