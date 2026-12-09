import torch, numpy as np, itertools, time
from itertools import combinations
torch.set_default_dtype(torch.float64)
import ame_fullopt as A
subs=A.subs
fail=(0,2,3,5); failT=tuple(sorted(fail)); compF=tuple(sorted(set(range(8))-set(fail)))
x0=torch.tensor(A.build_near(),dtype=torch.complex64)
I4=torch.eye(256,dtype=torch.complex64)/256
def mats(x,cuts):
    return torch.stack([x.permute(*S,*[k for k in range(8) if k not in S]).reshape(256,256) for S in cuts])
def devs(x,cuts):
    M=mats(x,cuts); rho=torch.bmm(M,M.conj().transpose(1,2)); d=rho-I4
    return (d.abs()**2).sum(dim=(1,2))
def apply_gate(x,U,i,j):
    perm=[i,j]+[k for k in range(8) if k not in (i,j)]
    inv=np.argsort(perm)
    y=x.permute(*perm).reshape(16,4096); y=U@y
    return y.reshape((4,)*8).permute(*inv)
def run(i,j,iters=200,seed=1,lr=0.02,noise=0.03):
    torch.manual_seed(seed)
    B=(torch.randn(16,16,dtype=torch.complex64)*noise).requires_grad_(True)
    opt=torch.optim.Adam([B],lr=lr)
    sep=[S for S in subs if ((i in S)!=(j in S))]
    good=[S for S in sep if tuple(sorted(S))!=failT and tuple(sorted(set(range(8))-set(S)))!=failT]
    failc=[S for S in sep if tuple(sorted(S))==failT or tuple(sorted(set(range(8))-set(S)))==failT]
    best=1e9; last=None
    for it in range(iters):
        opt.zero_grad()
        U=torch.linalg.matrix_exp(1j*(B+B.conj().T))
        x=apply_gate(x0,U,i,j)
        dg=devs(x,good); df=devs(x,failc)
        L=dg.sum()+df.sum(); L.backward(); opt.step()
        v=float(L.detach()); best=min(best,v)
        last=(float(dg.sum().detach()),float(df.sum().detach()))
    return best,last
if __name__=='__main__':
    for (i,j) in [(i,j) for i in fail for j in compF]:
        best,last=run(i,j)
        print(f'PAIR ({i},{j}) best {best:.8f} final good {last[0]:.8f} fail {last[1]:.8f}',flush=True)
