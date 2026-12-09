import numpy as np, torch, sys, time
torch.set_default_dtype(torch.float64)
try: torch.set_num_threads(2)
except Exception: pass
import union_stab as U
G=np.load('site_gf4_graph_G.npy')
psiG=U.graph_psi(G)
U0={0,3,5,6}
qubits_in=[]; qubits_out=[]
for p in range(8):
    qs=[2*p,2*p+1]
    (qubits_in if p in U0 else qubits_out).extend(qs)
def test_word(a,b,starts=4):
    words=[(0,0),(a,b)]
    phis=[torch.tensor(U.word_psi(psiG,0,0)),torch.tensor(U.word_psi(psiG,a,b))]
    L=2; best=(1e9,None)
    for st in range(starts):
        rng=np.random.default_rng(1000*st+ (a*131+b)%7919)
        p0=np.concatenate([rng.standard_normal(L),rng.standard_normal(L)])
        p=torch.tensor(p0,requires_grad=True)
        opt=torch.optim.LBFGS([p],lr=0.5,max_iter=25,history_size=20,tolerance_grad=1e-14,tolerance_change=1e-16,line_search_fn='strong_wolfe')
        stt={'best':1e9,'p':p0.copy(),'d':None}
        def closure():
            opt.zero_grad(); al=p[:L]+1j*p[L:]
            psi=sum(al[l]*phis[l] for l in range(L)); d=U.devs_from_psi(psi); Ls=d.sum(); Ls.backward()
            with torch.no_grad():
                v=float(d.sum())
                if v<stt['best']: stt['best']=v; stt['p']=p.detach().numpy().copy(); stt['d']=d.detach().numpy().copy()
            return Ls
        opt.step(closure)
        if stt['best']<best[0]: best=(stt['best'],stt['p'],stt['d'])
    return best
if __name__=='__main__':
    mode=sys.argv[1] if len(sys.argv)>1 else 'single'
    res=[]
    t0=time.time()
    if mode=='single':
        for q in range(16):
            for b in [0,1]:
                a=0 if b else (1<<q); bb=(1<<q) if b else 0
                l,p,d=test_word(a,bb)
                res.append((l,('Z' if b else 'X')+str(q)))
    elif mode=='across':
        for i in qubits_in:
            for j in qubits_out:
                for kind in ['XX','ZZ','XZ']:
                    a=(1<<i)|((1<<j) if kind!='ZZ' else 0)
                    bb=((1<<i) if kind!='XX' else 0)|(1<<j)
                    l,p,d=test_word(a,bb)
                    res.append((l,kind+'_%d_%d'%(i,j)))
    res.sort()
    for l,nm in res[:12]: print('%-8s loss %.4f/256'%(nm,l*256))
    print('best %.6f/256'%(res[0][0]*256),'t',time.time()-t0)
