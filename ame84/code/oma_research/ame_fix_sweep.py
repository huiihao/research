import torch, numpy as np, itertools, time
from itertools import combinations
import ame_fix2 as A
subs=A.subs; fail=A.fail; failT=A.failT; compF=A.compF
x0=A.x0; apply_gate=A.apply_gate; devs=A.devs; I4=A.I4
def run(i,j,iters=200,seed=1,lr=0.02,noise=0.03):
    torch.manual_seed(seed)
    B=(torch.randn(16,16,dtype=torch.complex64)*noise).requires_grad_(True)
    opt=torch.optim.Adam([B],lr=lr)
    sep=[S for S in subs if ((i in S)!=(j in S))]
    good=[S for S in sep if tuple(sorted(S))!=failT and tuple(sorted(set(range(8))-set(S)))!=failT]
    failc=[S for S in sep if tuple(sorted(S))==failT or tuple(sorted(set(range(8))-set(S)))==failT]
    best=1e9; traj=[]
    for it in range(iters):
        opt.zero_grad()
        U=torch.linalg.matrix_exp(1j*(B+B.conj().T))
        x=apply_gate(x0,U,i,j)
        dg=devs(x,good); df=devs(x,failc)
        L=dg.sum()+df.sum()
        L.backward(); opt.step()
        v=float(L.detach())
        if v<best: best=v
        if it%50==0: traj.append((it,float(dg.sum().detach()),float(df.sum().detach())))
    return best,traj,(i,j)
if __name__=='__main__':
    pairs=[(i,j) for i in fail for j in compF]
    for (i,j) in pairs:
        best,traj,p=run(i,j)
        print(f'PAIR {p} best {best:.8f} final good {traj[-1][1]:.8f} fail {traj[-1][2]:.8f}',flush=True)
