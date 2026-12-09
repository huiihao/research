import torch, numpy as np, time, sys, itertools
from itertools import combinations
torch.set_default_dtype(torch.float64)
torch.set_num_threads(4)

def gadd(a,b): return a^b
mul=[[0]*4 for _ in range(4)]; log={1:0,2:1,3:2}; pw={0:1,1:2,2:3}
for a in range(4):
    for b in range(4):
        mul[a][b]=0 if (a==0 or b==0) else pw[(log[a]+log[b])%3]
psi=np.zeros((4,)*4,dtype=complex)
for x in range(4):
    for y in range(4):
        psi[x,y,gadd(x,y),gadd(x,mul[2][y])]=0.25
PSI=torch.tensor(psi,dtype=torch.complex128)
subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
I=torch.eye(256,dtype=torch.complex128)/256

def make_topology(seed):
    rng=np.random.default_rng(seed)
    while True:
        slots=[(v,l) for v in range(6) for l in range(4)]
        perm=rng.permutation(24); phys=list(perm[:8]); rest=list(perm[8:])
        # skip if any tensor has >=3 physical (rank-deficient by f<=2 argument)
        f=[sum(1 for s in phys if slots[s][0]==v) for v in range(6)]
        if any(x>=3 for x in f): continue
        labels={}
        letters=[chr(ord('A')+i) for i in range(20)]
        for k,sl in enumerate(phys): labels[slots[sl]]=letters[k]
        bonds=[]
        for b in range(8):
            a1,a2=rest[2*b],rest[2*b+1]
            labels[slots[a1]]=letters[8+b]; labels[slots[a2]]=letters[8+b]
            bonds.append((slots[a1],slots[a2]))
        subs_str=[''.join(labels[(v,l)] for l in range(4)) for v in range(6)]
        out=''.join(letters[k] for k in range(8))
        return bonds,subs_str,out

def apply_leg(G,T,leg):
    T2=torch.tensordot(G,T,dims=([1],[leg]))
    return torch.movedim(T2,0,leg)

def build_tensors(Gs,bonds,assign):
    tens=[PSI.clone() for _ in range(6)]
    for b,(e1,e2) in enumerate(bonds):
        v,l=assign[b]  # apply G_b on endpoint assign
        tens[v]=apply_leg(Gs[b],tens[v],l)
    return tens

def loss_fn(tens,eq):
    T=torch.einsum(eq,*tens).reshape(4,4,4,4,4,4,4,4)
    T=T/T.norm()
    L=0.0
    for S in subs:
        cc=[k for k in range(8) if k not in S]
        M=T.permute(*S,*cc).reshape(256,256)
        rho=M@M.conj().T
        L=L+((rho-I).abs()**2).sum()
    return L

def run_topo(seed,iters=150,lr=0.05,verbose=False):
    bonds,subs_str,out=make_topology(seed)
    eq=','.join(subs_str)+'->'+out
    # assign each bond G to its first endpoint
    assign=[b[0] for b in bonds]
    rng=np.random.default_rng(seed+1000)
    As=[torch.tensor(rng.normal(size=(4,4))+1j*rng.normal(size=(4,4)),dtype=torch.complex128).requires_grad_(True) for _ in range(8)]
    opt=torch.optim.Adam(As,lr=lr)
    best=1e9; beststate=None; t0=time.time()
    for it in range(iters):
        opt.zero_grad()
        Gs=[]
        for A in As:
            Q,R=torch.linalg.qr(A); d=torch.diagonal(R); ph=d/(d.abs()+1e-30); Gs.append(Q*ph.conj().unsqueeze(0))
        tens=build_tensors(Gs,bonds,assign)
        L=loss_fn(tens,eq)
        L.backward(); opt.step()
        v=float(L.detach())
        if v<best: best=v
        if verbose and it%50==0: print(f'  seed {seed} it {it} L {v:.6f} ({v*256:.2f}/256) best {best:.6f} t {time.time()-t0:.1f}',flush=True)
    return best

if __name__=='__main__':
    seeds=[int(x) for x in sys.argv[1].split(',')] if len(sys.argv)>1 else list(range(8))
    iters=int(sys.argv[2]) if len(sys.argv)>2 else 150
    res=[]
    for s in seeds:
        b=run_topo(s,iters=iters,verbose=True)
        res.append((b,s)); print('TOPO',s,'BEST %.6f (x256 %.3f)'%(b,b*256),flush=True)
    res.sort(); print('OVERALL',res[:5])
