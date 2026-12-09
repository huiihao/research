import torch, numpy as np, time, sys
from itertools import combinations
torch.set_default_dtype(torch.float64)
torch.set_num_threads(8)

def gadd(a,b): return a^b
mul=[[0]*4 for _ in range(4)]; log={1:0,2:1,3:2}; pw={0:1,1:2,2:3}
for a in range(4):
    for b in range(4):
        mul[a][b]=0 if (a==0 or b==0) else pw[(log[a]+log[b])%3]
psiM=np.zeros((4,)*4,dtype=complex)
for x in range(4):
    for y in range(4):
        psiM[x,y,gadd(x,y),gadd(x,mul[2][y])]=0.25
O=np.load('O16_matrix.npy')
psiO=(O/4.0).reshape((4,)*4).astype(complex)

subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
I=torch.eye(256,dtype=torch.complex128)/256
S2=[list(S) for S in subs]

z=np.load('D:/lefttosolve/paper/ancillary/near_solution_gates.npz')
gates0=z['gates']; pairs=z['party_pairs']

def apply_gate(T,p,q,g):
    T=torch.movedim(T,(p,q),(0,1)); shp=T.shape
    T=(g@T.reshape(16,-1)).reshape(shp)
    return torch.movedim(T,(0,1),(p,q))
def state_from(A,T1,T2,gates):
    T1=torch.tensor(T1,dtype=torch.complex128); T2=torch.tensor(T2,dtype=torch.complex128)
    T=torch.einsum('abcd,efgh->abcdefgh',T1,T2).reshape((4,)*8)
    for g,(p,q) in zip(gates,pairs):
        T=apply_gate(T,int(p),int(q),g)
    return T
def loss_devs(T):
    T=T/T.norm(); L=0.0; devs=[]
    for S in S2:
        cc=[k for k in range(8) if k not in S]
        M=T.permute(*S,*cc).reshape(256,256); rho=M@M.conj().T
        d=((rho-I).abs()**2).sum(); L=L+d; devs.append(float(d))
    return L,devs
if __name__=='__main__':
    gates=[torch.tensor(g,dtype=torch.complex128) for g in gates0]
    for name,T1,T2 in [('MDS/MDS',psiM,psiM),('O16/O16',psiO,psiO),('O16/MDS',psiO,psiM),('MDS/O16',psiM,psiO)]:
        T=state_from(None,T1,T2,gates)
        L,d=loss_devs(T)
        print(name,'loss x256 %.4f'%(float(L)*256),'good',sum(1 for x in d if x<1e-9),'worst',sorted(d,reverse=True)[:3],flush=True)
    # optimize gates from saved for O16/O16 and MDS/MDS
    mode=sys.argv[1] if len(sys.argv)>1 else 'O16/O16'
    iters=int(sys.argv[2]) if len(sys.argv)>2 else 300
    lr=float(sys.argv[3]) if len(sys.argv)>3 else 0.01
    T1,T2={'MDS/MDS':(psiM,psiM),'O16/O16':(psiO,psiO),'O16/MDS':(psiO,psiM)}[mode]
    # parameterize gates via QR of unconstrained matrices initialized at saved gates
    As=[a.clone().requires_grad_(True) for a in gates]
    opt=torch.optim.Adam(As,lr=lr)
    best=9e9; t0=time.time()
    for it in range(iters):
        opt.zero_grad(); Gs=[]
        for A in As:
            Q,R=torch.linalg.qr(A); dg=torch.diagonal(R); ph=dg/(dg.abs()+1e-30); Gs.append(Q*ph.conj().unsqueeze(0))
        T=state_from(None,T1,T2,Gs); L,d=loss_devs(T)
        L.backward(); opt.step()
        v=float(L.detach())
        if v<best: best=v
        if it%50==0: print(f'[{mode}] it {it} L {v:.6f} ({v*256:.3f}/256) good {sum(1 for x in d if x<1e-9)} best {best:.6f} t {time.time()-t0:.1f}',flush=True)
    print(f'[{mode}] DONE best {best:.8f} ({best*256:.4f}/256)',flush=True)
