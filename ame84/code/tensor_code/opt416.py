import torch, numpy as np, time, sys
from itertools import combinations
torch.set_default_dtype(torch.float64)

def build_gf16():
    exp=[0]*30; log=[-1]*16; x=1
    for k in range(15):
        exp[k]=x; log[x]=k
        x<<=1
        if x&16: x^=19
    for k in range(15,30): exp[k]=exp[k-15]
    return exp,log
exp,log=build_gf16()
def gmul(a,b):
    if a==0 or b==0: return 0
    return exp[(log[a]+log[b])%15]

def ame416(alpha=2):
    psi=np.zeros((16,16,16,16),dtype=complex)
    for x in range(16):
        for y in range(16):
            psi[x,y,x^y,x^gmul(alpha,y)]=1/16
    return psi

subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
I=torch.eye(256,dtype=torch.complex128)/256
S2=torch.tensor(subs,dtype=torch.long)  # (35,4)

def apply_gates(T16, Us):
    # T16: (16,16,16,16); Us list of 4 unitaries (16,16) with T'[..a'..]=sum U[a',a]T[..a..]
    T=T16
    for k in range(4):
        T=torch.tensordot(Us[k],T,dims=([1],[k]))
        T=torch.movedim(T,0,k)
    return T

def cut_loss(T16, Us):
    T=apply_gates(T16,Us).reshape(4,4,4,4,4,4,4,4)
    L=0.0; devs=[]
    for S in subs:
        cc=[k for k in range(8) if k not in S]
        M=T.permute(*S,*cc).reshape(256,256)
        rho=M@M.conj().T
        d=((rho-I).abs()**2).sum()
        L=L+d; devs.append(float(d))
    return L,devs

def init_Us(seed, init='id', scale=0.3):
    torch.manual_seed(seed)
    Us=[]
    for k in range(4):
        if init=='id':
            A=torch.eye(16,dtype=torch.complex128)+scale*(torch.randn(16,16,dtype=torch.complex128))/4
        else:
            A=torch.randn(16,16,dtype=torch.complex128)
        Us.append(A)
    return Us

def unitarize(As):
    Us=[]
    for A in As:
        Q,R=torch.linalg.qr(A)
        # make deterministic: phase of diagonal of R
        d=torch.diagonal(R)
        ph=d/ (d.abs()+1e-30)
        Q=Q*ph.conj().unsqueeze(0)
        Us.append(Q)
    return Us

def run(seed,iters=400,lr=0.02,init='id',scale=0.3,tag='416'):
    As=[A.clone().requires_grad_(True) for A in init_Us(seed,init,scale)]
    opt=torch.optim.Adam(As,lr=lr)
    T16=torch.tensor(ame416())
    best=1e9; t0=time.time(); bestUs=None
    for it in range(iters):
        opt.zero_grad()
        Us=unitarize(As)
        L,devs=cut_loss(T16,Us)
        L.backward(); opt.step()
        v=float(L.detach())
        if v<best:
            best=v; bestUs=[U.detach().clone() for U in Us]
        if it%50==0:
            with torch.no_grad():
                Us2=unitarize([A.detach() for A in As])
                L2,devs2=cut_loss(T16,Us2)
                good=sum(1 for d in devs2 if d<1e-9)
            print(f'[{tag} s{seed} {init}] it {it} L {v:.6f} ({v*256:.3f}/256) good {good} best {best:.6f} t {time.time()-t0:.1f}s',flush=True)
    with torch.no_grad():
        Us2=unitarize([A.detach() for A in As]); L2,devs2=cut_loss(T16,Us2)
    print(f'[{tag} s{seed} {init}] DONE L {float(L2):.8f} ({float(L2)*256:.4f}/256) good {sum(1 for d in devs2 if d<1e-9)} maxdev {max(devs2):.3e}',flush=True)
    return best,bestUs

if __name__=='__main__':
    # initial loss
    torch.manual_seed(0)
    Us0=[torch.eye(16,dtype=torch.complex128) for _ in range(4)]
    L0,devs0=cut_loss(torch.tensor(ame416()),Us0)
    print('identity gates loss',float(L0),'x256=%.4f'%(float(L0)*256),'good',sum(1 for d in devs0 if d<1e-9),flush=True)
    mode=sys.argv[1] if len(sys.argv)>1 else 'id'
    seeds=[int(x) for x in sys.argv[2].split(',')] if len(sys.argv)>2 else [0]
    iters=int(sys.argv[3]) if len(sys.argv)>3 else 400
    lr=float(sys.argv[4]) if len(sys.argv)>4 else 0.02
    scale=float(sys.argv[5]) if len(sys.argv)>5 else 0.3
    for s in seeds:
        run(s,iters,lr,mode,scale)
