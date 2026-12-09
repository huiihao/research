import numpy as np, itertools, sys, time
n=7; N=14
rng=np.random.default_rng(1)
J=np.zeros((N,N),dtype=np.int64)
for i in range(n): J[i,n+i]=1; J[n+i,i]=1  # mod 2, -1=1
L0=np.zeros((1<<n,N),dtype=np.int64)
for k in range(1<<n):
    for i in range(n): L0[k,i]=(k>>i)&1
def blockwt(V):
    w=((V.reshape(-1,n,2)!=0).any(axis=2)).sum(axis=1)
    return int(w[V.any(axis=1)].min())
def transvect(L,v):
    # tau_v(x)=x+<x,v>v, <x,v>=x^T J v mod2
    s=(L@(J@v))%2
    return (L + s[:,None]*v[None,:])%2
def sample(T=100):
    L=L0.copy()
    for _ in range(T):
        v=rng.integers(0,2,size=N)
        if v.sum()==0: continue
        L=transvect(L,v)
    return L
if __name__=='__main__':
    trials=int(sys.argv[1]) if len(sys.argv)>1 else 5000
    t0=time.time(); best=0; hist={}
    for t in range(trials):
        L=sample(100)
        m=blockwt(L)
        hist[m]=hist.get(m,0)+1
        if m>best: best=m
        if m>=4:
            print('CANDIDATE min weight',m,'at trial',t); np.save('candidate_L.npy',L); break
    print('random-walk Lagrangians (F2^14, 100 transvections): trials',trials,'best min block wt',best,'hist',hist,'time %.1f'%(time.time()-t0))
    # also exhaustive zero-diagonal graph-form sample
    pairs=list(itertools.combinations(range(n),2))
    bestg=0; histg={}
    Ns=int(sys.argv[2]) if len(sys.argv)>2 else 300000
    Bs=np.array(list(itertools.product([0,1],repeat=n)),dtype=np.int64)
    for code in range(Ns):
        G2=np.zeros((n,n),dtype=np.int64)
        for k,(i,j) in enumerate(pairs):
            if (code>>k)&1: G2[i,j]=G2[j,i]=1
        C=(Bs@G2)%2
        w=(((Bs!=0)|(C!=0)).sum(axis=1)); m=int(w[Bs.any(axis=1)].min())
        histg[m]=histg.get(m,0)+1
        if m>bestg: bestg=m
    print('F2 zero-diagonal graph-form sample N=%d: best min block wt %d hist %s'%(Ns,bestg,histg))
