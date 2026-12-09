# -*- coding: utf-8 -*-
"""Union-stabilizer states on 16 qubits grouped into 8 ququarts (F2xF2 convention).
|psi> = sum_l alpha_l W_l |G>, W_l = X^a Z^b, |G> 16-qubit graph state.
Optimize alpha on the 35-cut AME loss.
Usage: python union_stab.py MODE L SEED NCONFIG
  MODE in {rand, fewq, cws}
"""
import numpy as np, torch, itertools, sys, time
torch.set_default_dtype(torch.float64)
try: torch.set_num_threads(4)
except Exception: pass
N=1<<16
IDX=np.arange(N,dtype=np.int64)
POP=np.array([bin(i).count('1') for i in range(N)],dtype=np.int64)
XX=np.array(list(itertools.product([0,1],repeat=16)),dtype=np.int64)  # 65536 x 16
subs=[]
for S in itertools.combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
I256=torch.eye(256,dtype=torch.complex128)/256

def graph_psi(G):
    U=np.triu(G,1)
    Q=((XX@U.T)*XX).sum(axis=1)%2
    return ((-1.0)**Q)/256.0

def word_psi(psiG,a,b):
    src=(IDX^a)&(N-1)
    sign=1.0-2.0*((POP[IDX & b]&1).astype(np.float64))
    return psiG[src]*sign

def devs_from_psi(psi):
    psi=psi/psi.norm()
    T=psi.reshape((2,)*16).reshape((4,)*8)
    out=[]
    for S in subs:
        c=[k for k in range(8) if k not in S]
        M=T.permute(*S,*c).reshape(256,256)
        rho=M@M.conj().T
        out.append(((rho-I256).conj()*(rho-I256)).sum().real)
    return torch.stack(out)

def optimize_config(G,words,starts=3,iters=40):
    psiG=graph_psi(G)
    phis=[torch.tensor(word_psi(psiG,a,b)) for a,b in words]
    L=len(words); best=(1e9,None,None)
    for st in range(starts):
        rng=np.random.default_rng(st*7919+int(np.random.default_rng().integers(1<<30)))
        p0=np.concatenate([rng.standard_normal(L),rng.standard_normal(L)])
        p=torch.tensor(p0,requires_grad=True)
        opt=torch.optim.LBFGS([p],lr=0.5,max_iter=25,history_size=20,tolerance_grad=1e-14,tolerance_change=1e-16,line_search_fn='strong_wolfe')
        state={'best':1e9,'p':p0.copy(),'d':None}
        def closure():
            opt.zero_grad()
            alpha=p[:L]+1j*p[L:]
            psi=sum(alpha[l]*phis[l] for l in range(L))
            d=devs_from_psi(psi); Ls=d.sum(); Ls.backward()
            with torch.no_grad():
                v=float(d.sum())
                if v<state['best']: state['best']=v; state['p']=p.detach().numpy().copy(); state['d']=d.detach().numpy().copy()
            return Ls
        opt.step(closure)
        if state['best']<best[0]:
            best=(state['best'],state['p'],state['d'])
    return best

def random_graph(rng,n=16):
    G=np.zeros((n,n),dtype=np.int64)
    for i in range(n):
        for j in range(i+1,n):
            G[i,j]=G[j,i]=int(rng.integers(2))
    return G

def config_words(mode,rng,L):
    words=[]
    if mode=='rand':
        for _ in range(L): words.append((int(rng.integers(1<<16)),int(rng.integers(1<<16))))
    elif mode=='fewq':
        k=int(rng.integers(1,5))  # support on first k qubits
        for _ in range(L):
            a=int(rng.integers(1<<k)); b=int(rng.integers(1<<k))
            words.append((a,b))
    else: raise ValueError(mode)
    return words

if __name__=='__main__':
    mode=sys.argv[1]; L=int(sys.argv[2]); seed=int(sys.argv[3]); ncfg=int(sys.argv[4])
    rng=np.random.default_rng(seed)
    t0=time.time(); best=(1e9,None,None)
    for ci in range(ncfg):
        G=random_graph(rng)
        words=config_words(mode,rng,L)
        # skip degenerate (words equal mod stabilizer unlikely); skip duplicate words
        if len(set(words))<L: continue
        b=optimize_config(G,words,starts=3,iters=40)
        if b[0]<best[0]:
            best=(b[0],(G,words),b[2])
            print('cfg %d L=%d new best %.6f/256 good %d t %.1f'%(ci,L,b[0]*256,int((b[2]<1e-9).sum()),time.time()-t0),flush=True)
        if ci%10==0: print('  cfg',ci,'L',L,'best',best[0]*256,'t',time.time()-t0,flush=True)
    print('DONE mode %s L %d ncfg %d best %.6f/256 good %d'%(mode,L,ncfg,best[0]*256,int((best[2]<1e-9).sum()) if best[2] is not None else -1),flush=True)
    if best[1] is not None:
        G,words=best[1]
        np.savez('D:/lefttosolve/oma-research/union_best_%s_L%d_s%d.npz'%(mode,L,seed),G=G,words=np.array(words),alpha=best[1] if False else np.array([]))
