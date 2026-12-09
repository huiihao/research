import torch, numpy as np, time, sys
from itertools import combinations
torch.set_default_dtype(torch.float64)
subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
S0=(0,1,2,3); S0T=tuple(sorted(S0))
I=torch.eye(256,dtype=torch.complex128)/256
w=np.exp(2j*np.pi/256)
F0=torch.tensor(np.array([[w**(a*b) for b in range(256)] for a in range(256)],dtype=np.complex128))/16
def T_from_U(U):
    return U.reshape((4,)*8)/16
def loss34(T):
    L=0.0
    for S in subs:
        if tuple(sorted(S))==S0T: continue
        cc=[k for k in range(8) if k not in S]
        M=T.permute(*S,*cc).reshape(256,256); rho=M@M.conj().T
        L=L+((rho-I).abs()**2).sum()
    return L
def devs(T):
    out=[]
    for S in subs:
        cc=[k for k in range(8) if k not in S]
        M=T.permute(*S,*cc).reshape(256,256); rho=M@M.conj().T
        out.append((float(((rho-I).abs()**2).sum()),S))
    out.sort(reverse=True); return out
def run(iters,lr,seed,init):
    torch.manual_seed(seed)
    if init=='zero':
        a=torch.zeros(256,dtype=torch.float64); b=torch.zeros(256,dtype=torch.float64)
    else:
        a=torch.randn(256,dtype=torch.float64)*0.5; b=torch.randn(256,dtype=torch.float64)*0.5
    a.requires_grad_(True); b.requires_grad_(True)
    opt=torch.optim.Adam([a,b],lr=lr)
    best=1e9; t0=time.time()
    for it in range(iters):
        opt.zero_grad()
        U=torch.exp(1j*a).unsqueeze(1)*F0*torch.exp(1j*b).unsqueeze(0)
        T=T_from_U(U); L=loss34(T)
        L.backward(); opt.step()
        v=float(L.detach())
        if v<best: best=v
        if it%100==0:
            with torch.no_grad():
                d=devs(T)
            print(f'[{init} {seed}] it {it} L34 {v:.6f} ({v*256:.3f}/256) good {sum(1 for x in d if x[0]<1e-9)} best {best:.6f} t {time.time()-t0:.1f}s',flush=True)
    with torch.no_grad():
        U=torch.exp(1j*a).unsqueeze(1)*F0*torch.exp(1j*b).unsqueeze(0); T=T_from_U(U); d=devs(T)
    print(f'[{init} {seed}] DONE L34 {best:.8f} ({best*256:.4f}/256) good {sum(1 for x in d if x[0]<1e-9)} worst {d[0]}',flush=True)
if __name__=='__main__':
    run(int(sys.argv[1]) if len(sys.argv)>1 else 300, float(sys.argv[2]) if len(sys.argv)>2 else 0.01, int(sys.argv[3]) if len(sys.argv)>3 else 0, sys.argv[4] if len(sys.argv)>4 else 'zero')
