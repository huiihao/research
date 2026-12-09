import numpy as np, itertools, sys, time
rng=np.random.default_rng(0)
n=7
# all Z4^7 vectors
A_all=np.array(list(itertools.product(range(4),repeat=n)),dtype=np.int64)  # 16384 x 7
wtA=(A_all!=0).sum(axis=1)
J4=np.zeros((2*n,2*n),dtype=np.int64)  # symplectic form matrix: <u,v>=u^T J v
for i in range(n):
    J4[i,n+i]=1; J4[n+i,i]=-1
def graph_state_min(Γ, early=True):
    B=(A_all@Γ.T)%4
    blocks=((A_all!=0)|(B!=0)).sum(axis=1)
    if early:
        m=blocks[(wtA<=3)&(wtA>0)].min()
        if m<=3: return m, False
    return int(blocks[1:].min()), True
def pi_of_S(Γ):
    # S = {(a, Γa)}; pi(S) = {(a mod2, (Γa) mod2)}
    U=np.unique(np.concatenate([A_all%2, ((A_all@Γ.T)%4)%2],axis=1),axis=0)
    return U
def symp2(u,v):  # mod-2 form on 14 bits
    return int((u[:n]@v[n:]+u[n:]@v[:n])%2)  # a.b' + b.a' (char2)
def orth_complement(U):
    # all x in F2^14 with <x,u>=0 for all u in U
    allv=np.array(list(itertools.product([0,1],repeat=2*n)),dtype=np.int64)
    M = (allv[:,:n]@U[:,n:].T + allv[:,n:]@U[:,:n].T)%2  # 16384 x |U|
    return allv[np.all(M==0,axis=1)]
if __name__=='__main__':
    mode=sys.argv[1] if len(sys.argv)>1 else 'normal'
    if mode=='normal':
        for t in range(5):
            Γ=rng.integers(0,4,size=(n,n)); Γ=(Γ+Γ.T)%4
            m,full=graph_state_min(Γ,early=False)
            U=pi_of_S(Γ); a=int(np.log2(len(U)))
            allS=np.concatenate([A_all,(A_all@Γ.T)%4],axis=1)%4
            # S cap T: vectors with entries 0 or 2
            mask=np.all((allS%2)==0,axis=1)
            ScapT=allS[mask]
            Uc=orth_complement(U)
            twoUc=(2*np.array(list(itertools.product([0,1],repeat=2*n)),dtype=np.int64))[np.all((np.array(list(itertools.product([0,1],repeat=2*n)),dtype=np.int64)@U.T)%2==0,axis=1)] if False else None
            # build 2*U^perp properly
            allv=np.array(list(itertools.product([0,1],repeat=2*n)),dtype=np.int64)
            inUc=allv[np.all((allv@U.T)%2==0,axis=1)] if False else None
            # <x,u>=x^T J u mod2
            def in_orth(x): return np.all((x@J4@U.T)%2==0)
            Uc=allv[np.array([in_orth(x) for x in allv])]
            twoUc=2*Uc
            setS=set(map(tuple,ScapT.tolist())); set2=set(map(tuple,twoUc.tolist()))
            print('trial',t,'a=dim pi(S)=',a,'|S cap T|=',len(ScapT),'2^{14-a}=',2**(14-a),'|U^perp|=',len(Uc))
            print('   S cap T == 2 U^perp ?',setS==set2)
            # min block weight of S and of U^perp (block weight = # nonzero blocks of 2 bits)
            def blockwt(vecs):
                w=((vecs.reshape(-1,n,2)!=0).any(axis=2)).sum(axis=1)
                return int(w[vecs.any(axis=1)].min())
            nz=~np.all(allS==0,axis=1)
            print('   min block wt S =',blockwt(allS[nz]),'  min block wt U^perp =',blockwt(Uc) if len(Uc)>1 else 'only0')
            # isotropic?
            iso=all(int((u@J4@v)%4)==0 for u in allS[::997] for v in allS[::991])
            print('   sampled isotropy holds:',iso)
    elif mode=='search4':
        # random Z4 graph states: look for min block weight>=4
        N=int(sys.argv[2]) if len(sys.argv)>2 else 20000
        t0=time.time(); best=0; bG=None; pass1=0
        for t in range(N):
            Γ=rng.integers(0,4,size=(n,n)); Γ=(Γ+Γ.T)%4
            m,full=graph_state_min(Γ,early=True)
            pass1+=full
            if m>best: best=m; bG=Γ.copy()
            if full:
                print('FULL CHECK trial',t,'min',m,flush=True)
                if m>=4: print('CANDIDATE'); break
        print('Z4 graph-state search N=%d: best min block weight %d, full checks %d, time %.1f'%(N,best,pass1,time.time()-t0))
    elif mode=='search2':
        # F2 graph-form Lagrangians: exhaustive over 2^21 symmetric Gamma_2
        from itertools import combinations
        pairs=list(combinations(range(n),2)); diag=list(range(n))
        # 21 off-diagonal + 7 diagonal? Use zero diagonal graph states first (21 bits)
        N=int(sys.argv[2]) if len(sys.argv)>2 else 2000000
        t0=time.time(); best=0; worstG=None
        Bs=np.array(list(itertools.product([0,1],repeat=n)),dtype=np.int64)  # 128 x 7
        wtB=(Bs!=0).sum(axis=1)
        for code in range(N):
            bits=np.array([(code>>k)&1 for k in range(len(pairs))],dtype=np.int64)
            G2=np.zeros((n,n),dtype=np.int64)
            for k,(i,j) in enumerate(pairs): G2[i,j]=G2[j,i]=bits[k]
            C=(Bs@G2)%2
            blocks=((Bs!=0)|(C!=0)).sum(axis=1)
            m=int(blocks.min())
            if m>best: best=m; worstG=(code,bits)
            if m>=4:
                print('CANDIDATE F2 Lagrangian min weight',m,'code',code); break
        print('F2 graph-form Lagrangian search (zero diagonal) N=%d: best min block weight %d  time %.1f'%(N,best,time.time()-t0))
