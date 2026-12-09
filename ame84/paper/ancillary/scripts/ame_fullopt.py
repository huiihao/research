import torch, numpy as np, itertools, time, sys
from itertools import combinations
torch.set_default_dtype(torch.float64)

def build_subs():
    subs=[]
    for S in combinations(range(8),4):
        if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
    return subs
subs=build_subs()

def build_jiyong():
    mul=[[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]]
    G=[[0,0,1,0,1,2,2,1],[0,0,2,2,1,1,1,0],[1,2,0,3,2,0,1,3],[0,2,3,0,1,0,3,1],
       [1,1,2,1,0,1,0,2],[2,1,0,0,1,0,3,1],[2,1,1,3,0,3,0,0],[1,0,3,1,2,1,0,0]]
    def tr4(x): return 1 if x in (2,3) else 0
    X=np.array(list(itertools.product(range(4),repeat=8)),dtype=np.int64)
    psi=np.zeros(65536,dtype=complex)
    for idx,x in enumerate(X):
        q=0
        for i in range(8):
            for j in range(i+1,8): q^=mul[G[i][j]][mul[x[i]][x[j]]]
        psi[idx]=(-1.0)**tr4(q)/256.0
    return psi.reshape((4,)*8)

def build_near():
    # AME(4,4) from GF(4) MOLS
    mul=[[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]]
    psi=np.zeros((4,)*4,dtype=complex)
    for x in range(4):
        for y in range(4):
            psi[x,y,x^y,x^mul[2][y]]=0.25
    psi8=np.kron(psi.reshape(-1),psi.reshape(-1)).reshape((4,)*8)
    U=np.load('D:/lefttosolve/oma-research/ame8_Us_best2.npy')
    T=psi8.transpose((0,4,1,5,2,6,3,7)).reshape(16,16,16,16)
    for ax in range(4):
        T=np.moveaxis(T,ax,0); T=U[ax]@T.reshape(16,-1); T=T.reshape((16,)*4); T=np.moveaxis(T,0,ax)
    return T.reshape((4,)*8).transpose((0,2,4,6,1,3,5,7))

def devs_all(T):
    out=[]
    for S in subs:
        comp=[k for k in range(8) if k not in S]
        M=T.permute(*S,*comp).reshape(256,256)
        rho=M@M.conj().T
        out.append(float((rho.conj()*rho).sum().real-1/256))
    return out

def bench():
    T=torch.tensor(build_jiyong())
    print('jiyong devs',['%.3e'%d for d in sorted(devs_all(T),reverse=True)[:3]])
    Tn=torch.tensor(build_near())
    print('near devs',['%.3e'%d for d in sorted(devs_all(Tn),reverse=True)[:3]])

def run(init, iters, lr, seed, tag, noise=0.0, every=100):
    torch.manual_seed(seed)
    base=torch.tensor(init,dtype=torch.complex128).reshape(-1)
    if noise>0:
        base=base+noise*(torch.randn_like(base)+1j*torch.randn_like(base))/np.sqrt(65536)
    p=base.clone().requires_grad_(True)
    opt=torch.optim.Adam([p],lr=lr)
    best=1e9; t0=time.time()
    for it in range(iters):
        opt.zero_grad()
        psi=p/p.norm()
        T=psi.reshape((4,)*8)
        L=0
        for S in subs:
            comp=[k for k in range(8) if k not in S]
            M=T.permute(*S,*comp).reshape(256,256)
            rho=M@M.conj().T
            L=L+(rho.conj()*rho).sum().real
        L=L-35/256
        L.backward(); opt.step()
        v=float(L.detach())
        if v<best: best=v
        if it%every==0:
            print(f'[{tag}] it {it} L {v:.9f} ({v*256:.4f}/256) best {best:.9f} t {time.time()-t0:.1f}s',flush=True)
    print(f'[{tag}] DONE best {best:.9f} ({best*256:.5f}/256)',flush=True)
    return best, p.detach()

if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='bench':
        bench()
    else:
        tag=sys.argv[1]; iters=int(sys.argv[2]); lr=float(sys.argv[3]); seed=int(sys.argv[4]); noise=float(sys.argv[5])
        init = build_jiyong() if tag.startswith('jiyong') else build_near()
        run(init,iters,lr,seed,tag,noise)
