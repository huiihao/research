import torch, numpy as np, time
torch.set_default_dtype(torch.float64)
import ame_fullopt as A
subs=A.subs
fail=(0,2,3,5); failT=tuple(sorted(fail)); compF=list(set(range(8))-set(fail))
x0=torch.tensor(A.build_near(),dtype=torch.complex64)
I4=torch.eye(256,dtype=torch.complex64)/256
def devs_all(x):
    out=0.0; det=[]
    for S in subs:
        cc=[k for k in range(8) if k not in S]
        M=x.permute(*S,*cc).reshape(256,256); rho=M@M.conj().T
        d=(rho-I4).abs()**2; s=d.sum(); out=out+s; det.append((S,float(s),int((torch.linalg.eigvalsh(rho)>1e-6).sum())))
    return out,det
def apply_gate(x,U,i,j):
    perm=[i,j]+[k for k in range(8) if k not in (i,j)]
    inv=np.argsort(perm); y=x.permute(*perm).reshape(16,4096); y=U@y
    return y.reshape((4,)*8).permute(*inv)
def run(pairs,iters=300,lr=0.01,seed=4):
    torch.manual_seed(seed)
    Bs=[(torch.randn(16,16,dtype=torch.complex64)*0.03).requires_grad_(True) for _ in pairs]
    opt=torch.optim.Adam(Bs,lr=lr)
    best=1e9; t0=time.time()
    for it in range(iters):
        opt.zero_grad(); x=x0
        for B,(i,j) in zip(Bs,pairs):
            U=torch.linalg.matrix_exp(1j*(B+B.conj().T)); x=apply_gate(x,U,i,j)
        L,_=devs_all(x)
        L.backward(); opt.step()
        v=float(L.detach()); best=min(best,v)
        if it%50==0: print(f'[pairs {pairs}] it {it} L {v:.8f} ({v*256:.3f}/256) best {best:.8f} t {time.time()-t0:.1f}s',flush=True)
    L,det=devs_all(x); det.sort(key=lambda z:-z[1])
    print(f'[pairs {pairs}] DONE L {float(L)-35/256:.8f} worst {det[0]}',flush=True)
if __name__=='__main__':
    run([(0,4),(3,7)],300,0.01)
    run([(0,6),(2,7)],300,0.01)
    run([(0,4),(2,6),(3,7)],300,0.01)
