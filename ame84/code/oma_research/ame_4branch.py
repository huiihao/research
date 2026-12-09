import torch, numpy as np, time, sys
from itertools import combinations
torch.set_default_dtype(torch.float64)
import ame_fullopt as A
subs=A.subs; I=torch.eye(256,dtype=torch.complex128)/256
def flat(T,S):
    cc=[k for k in range(8) if k not in S]
    return T.transpose(list(S)+cc).reshape(256,256)
def prep(states, use=('all',)):
    k=len(states); Xs=[]
    for S in subs:
        Ms=[flat(s,S) for s in states]
        block=np.zeros((k,k,256,256),dtype=np.complex64)
        for i in range(k):
            for j in range(k):
                block[i,j]=(Ms[i]@Ms[j].conj().T).astype(np.complex64)
        Xs.append(block)
    return torch.tensor(np.stack(Xs))  # (35,k,k,256,256)
def optimize(X,k,starts=30,steps=300,lr=0.05,gpu=False):
    X=X.to(torch.complex128)
    best=1e9; bc=None; t0=time.time()
    for st in range(starts):
        torch.manual_seed(st)
        c=(torch.randn(k,dtype=torch.float64)+1j*torch.randn(k,dtype=torch.float64))
        c.requires_grad_(True); opt=torch.optim.Adam([c],lr=lr)
        for it in range(steps):
            opt.zero_grad()
            cc=c/(c.abs().pow(2).sum().sqrt())
            C=cc.unsqueeze(1)*cc.conj().unsqueeze(0)
            rho=torch.einsum('ij,sijab->sab',C,X)
            L=((rho-I).abs()**2).sum()
            L.backward(); opt.step()
        with torch.no_grad():
            cc=c/(c.abs().pow(2).sum().sqrt())
            C=cc.unsqueeze(1)*cc.conj().unsqueeze(0)
            rho=torch.einsum('ij,sijab->sab',C,X)
            devs=((rho-I).abs()**2).sum(dim=(1,2))
            L=float(devs.sum())
        if L<best:
            best=L; bc=cc.detach().cpu().numpy().copy(); bdevs=devs.cpu().numpy()
        if st%5==0: print(f'[k={k}] start {st} L {L:.6f} ({L*256:.3f}/256) best {best:.6f} t {time.time()-t0:.1f}s',flush=True)
    print(f'[k={k}] DONE best {best:.8f} ({best*256:.5f}/256) good {(bdevs<1e-9).sum()} max {bdevs.max():.3e}',flush=True)
    print('coeffs',bc,flush=True)
    return best,bc
if __name__=='__main__':
    B=A.build_near().reshape((4,)*8).astype(np.complex128)
    S=np.load('sparse1024.npy'); S=S/np.linalg.norm(S); S=S.reshape((4,)*8)
    rng=np.random.default_rng(3)
    P1=tuple(rng.permutation(8)); P2=tuple(rng.permutation(8))
    B1=B.transpose(P1); B2=B.transpose(P2)
    states=[B,S,B1,B2]
    # failing cuts
    for nm,s in [('B',B),('S',S),('B1',B1),('B2',B2)]:
        ds=sorted(((float(np.linalg.norm((flat(s,SS)@flat(s,SS).conj().T)-np.eye(256)/256)**2),SS)) for SS in subs)[-1]
        print(nm,'worst',ds,flush=True)
    X=prep(states)
    print('X bytes',X.numel()*X.element_size()/1e6,'MB',flush=True)
    optimize(X,4,starts=int(sys.argv[1]) if len(sys.argv)>1 else 12,steps=int(sys.argv[2]) if len(sys.argv)>2 else 300)
