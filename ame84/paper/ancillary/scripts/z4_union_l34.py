"""Quick L=3/L=4 check with Z4-Weyl words on the GF(4)/16-qubit seed.

Branch states W_l|G>, coefficients optimized on the 35-cut loss (normalized).
"""
import numpy as np, torch, sys, time
from itertools import combinations
torch.set_default_dtype(torch.float64); torch.set_num_threads(2)
subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
I256=torch.eye(256,dtype=torch.complex128)/256
X=np.array([[1 if (a+1)%4==b else 0 for b in range(4)] for a in range(4)],dtype=complex)
Z=np.diag([1,1j,-1,-1j]).astype(complex)
Mloc={(a,b):np.linalg.matrix_power(X,a)@np.linalg.matrix_power(Z,b) for a in range(4) for b in range(4)}
psi=np.load('D:/lefttosolve/oma-research/site_gf4_graph34.npy').reshape((4,)*8).astype(complex); psi/=np.linalg.norm(psi)
def apply_word(psi,a,b):
    T=psi.copy()
    for i in range(8):
        perm=[i]+[k for k in range(8) if k!=i]; inv=np.argsort(perm)
        T=(Mloc[(int(a[i])%4,int(b[i])%4)]@T.transpose(perm).reshape(4,-1)).reshape((4,)*8).transpose(inv)
    return T
def devs_of(P):
    T=P.reshape((4,)*8); out=[]
    for S in subs:
        c=[k for k in range(8) if k not in S]
        M=T.permute(*S,*c).reshape(256,256); rho=M@M.conj().T
        out.append(((rho-I256).conj()*(rho-I256)).sum().real)
    return torch.stack(out)
def state_of(pvs,L):
    al=torch.tensor(pvs[:L])+1j*torch.tensor(pvs[L:])
    return sum(al[l]*BR[l] for l in range(L))
def run(words,starts=3,iters=25):
    global BR
    BR=[torch.tensor(psi.reshape(-1))]+[torch.tensor(apply_word(psi,a,b).reshape(-1)) for (a,b) in words]
    L=len(BR); best=(1e9,None)
    rng=np.random.default_rng(0)
    for st in range(starts):
        p0=np.concatenate([rng.standard_normal(L),rng.standard_normal(L)])
        p=torch.tensor(p0,requires_grad=True)
        opt=torch.optim.LBFGS([p],lr=0.5,max_iter=iters,history_size=20,tolerance_grad=1e-14,
                              tolerance_change=1e-16,line_search_fn='strong_wolfe')
        state={'best':1e9,'p':p0.copy(),'d':None}
        def closure():
            opt.zero_grad()
            al=p[:L]+1j*p[L:]
            psi2=sum(al[l]*BR[l] for l in range(L)); psi2=psi2/psi2.norm()
            d=devs_of(psi2); loss=d.sum(); loss.backward()
            with torch.no_grad():
                v=float(d.sum())
                if v<state['best']: state['best']=v; state['p']=p.detach().numpy().copy(); state['d']=d.numpy().copy()
            return loss
        opt.step(closure)
        if state['best']<best[0]: best=(state['best'],state['p'],state['d'])
    return best
# single-party 2-torsion words
passers=[]
for p in range(8):
    for (a,b) in [(2,0),(0,2),(2,2)]:
        av=[0]*8; bv=[0]*8; av[p]=a; bv[p]=b; passers.append((tuple(av),tuple(bv)))
print('passers',len(passers),flush=True)
rng=np.random.default_rng(1)
def report(tag,words):
    t0=time.time(); b=run(words,starts=3,iters=20)
    d=b[2]; tot=float(d.sum())
    print(f'{tag}: total {tot*256:.4f}/256 good {int((d<1e-12).sum())}/35 best cut {float(d.max())*256:.4f}/256 t {time.time()-t0:.0f}s',flush=True)
    return tot,d
# one triple and one quadruple from the first few passers
trip=[passers[0],passers[3],passers[6]]
quad=[passers[0],passers[3],passers[6],passers[9]]
report('L=3 triple 036',trip)
report('L=4 quadruple 0369',quad)
# a few random triples
for k in range(3):
    idx=rng.choice(len(passers),size=2,replace=False)
    report(f'L=3 random{k}',[passers[int(idx[0])],passers[int(idx[1])]])
