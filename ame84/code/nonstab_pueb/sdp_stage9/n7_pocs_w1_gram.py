"""Low-memory JOINT-Gram POCS for R1 + all 364 weight-1 pure-zero orbits.

The 796 equality rows (150 R1 + 646 orbit Hermitian rows) are stored in a
disk memmap (n7_w1_rows.dat, ~2.2 GB); the Gram matrix (796x796) is computed
blockwise; the affine projection uses the joint pseudoinverse.  Process RSS
stays around 0.5-1 GB (page cache is evictable).

Usage:
  python n7_pocs_w1_gram.py build        # build rows + Gram + Ginv (writes files)
  python n7_pocs_w1_gram.py run [NITER]  # iterate (resumes from checkpoint)
"""
import numpy as np, itertools, time, pickle, sys, os
from math import factorial

def build():
    t0=time.time()
    with open('n7_setup.pkl','rb') as f: S=pickle.load(f)
    blocks=S['blocks']; dvals=np.array([b[3] for b in blocks]); n_total=S['n_total']
    with open('n7_elements.pkl','rb') as f: E=pickle.load(f)
    letter_orbits=E['letter_orbits']; M0=E['M0']; M2=E['M2']; D=E['D']; C4=E['C4']
    n=len(blocks); mvals=[b[2] for b in blocks]
    off=np.zeros(n+1,dtype=np.int64)
    for i in range(n): off[i+1]=off[i]+mvals[i]*mvals[i]
    N=int(off[-1])
    def flat(bl): return np.concatenate([b.ravel() for b in bl])
    def unflat(x): return [x[off[i]:off[i+1]].reshape(mvals[i],mvals[i]) for i in range(n)]
    def blk_sum(a,b): return [a[i]-b[i] for i in range(n)]
    def blk_scale(a,c): return [c*a[i] for i in range(n)]
    def wt(combo): return n_total-sum(1 for c in combo if c==0)
    rows=[]
    rows.append((D[0],1.0,'eq'))
    for oi,(combo,size) in enumerate(letter_orbits): rows.append((blk_sum(M0[oi],D[oi]),0.0,'eq'))
    for oi,(combo,size) in enumerate(letter_orbits): rows.append((blk_sum(M2[oi],blk_scale(D[oi],4096.0)),0.0,'eq'))
    Aforms=[]
    for j in range(n_total+1):
        acc=[np.zeros((mvals[i],mvals[i]),dtype=complex) for i in range(n)]
        for oi,(combo,size) in enumerate(letter_orbits):
            if wt(combo)==j:
                for i in range(n): acc[i]+=size*M0[oi][i]
        Aforms.append(acc)
    def kraw(j,i,nt,q):
        from math import comb
        return sum(((-1)**al)*(q-1)**(j-al)*comb(i,al)*comb(nt-i,j-al) for al in range(j+1))
    for j in range(n_total+1):
        M=[sum(kraw(j,i,n_total,16)*Aforms[i][bi] for i in range(n_total+1))/4096.0 - Aforms[j][bi] for bi in range(n)]
        rows.append((M,0.0,'eq' if 1<j<4 else 'ineq'))
    Iblocks=[np.eye(mvals[i],dtype=complex) for i in range(n)]
    rows.append((Iblocks,4096.0,'eq'))
    rows.append((C4,float(4**14//16),'eq'))
    r1eq=[]; r1b=[]; r1in=[]; r1bin=[]
    for M,rhs,kind in rows:
        Hre=[(M[i]+M[i].conj().T)/2 for i in range(n)]
        h=flat([Hre[i].conj() for i in range(n)])
        if kind=='eq':
            r1eq.append(h); r1b.append(rhs)
            Him=[(M[i]-M[i].conj().T)/(2j) for i in range(n)]
            if sum(np.linalg.norm(H) for H in Him)>1e-12:
                r1eq.append(flat([Him[i].conj() for i in range(n)])); r1b.append(0.0)
        else:
            r1in.append(h); r1bin.append(rhs)
    del E, M0, M2, D, C4, Aforms, rows, Iblocks
    f=open('n7_w1_rows.dat','wb')
    bs=[]
    def wr(h,b):
        nrm=np.linalg.norm(h)
        if nrm>1e-12:
            f.write((h/nrm).tobytes()); bs.append(b/nrm)
    for h,b in zip(r1eq,r1b): wr(h,b)
    r1in_n=[]; r1bin_n=[]
    for h,b in zip(r1in,r1bin):
        nrm=np.linalg.norm(h)
        r1in_n.append(h/nrm); r1bin_n.append(b/nrm)
    r1in=np.array(r1in_n); r1bin=np.array(r1bin_n)
    print('R1 eq rows',len(bs),'t=%.0f'%(time.time()-t0),flush=True)
    H=np.load('n7_w1_orbits.npy',mmap_mode='r')
    for oi in range(H.shape[0]):
        Eo=unflat(np.conj(np.array(H[oi])))
        Hre=[(Eo[i]+Eo[i].conj().T)/2 for i in range(n)]
        wr(flat([Hre[i].conj() for i in range(n)]),0.0)
        Him=[(Eo[i]-Eo[i].conj().T)/(2j) for i in range(n)]
        g=flat([Him[i].conj() for i in range(n)])
        if np.linalg.norm(g)>1e-12: wr(g,0.0)
        if oi%50==0: print('orbit',oi,'rows',len(bs),'t=%.0f'%(time.time()-t0),flush=True)
    f.close()
    M=len(bs)
    np.save('n7_w1_b.npy',np.array(bs,dtype=complex))
    np.savez('n7_w1_ineq.npz',r=np.array(r1in),b=np.array(r1bin))
    print('rows written M=%d; computing Gram'%M,flush=True)
    Eq=np.memmap('n7_w1_rows.dat',dtype=np.complex128,mode='r',shape=(M,N))
    G=np.empty((M,M),dtype=complex)
    B=32
    for i0 in range(0,M,B):
        A=np.array(Eq[i0:min(i0+B,M)])
        for j0 in range(0,M,B):
            Bb=np.array(Eq[j0:min(j0+B,M)])
            G[i0:i0+A.shape[0],j0:j0+Bb.shape[0]]=A@Bb.conj().T
        print('Gram row block',i0,'t=%.0f'%(time.time()-t0),flush=True)
    G=(G+G.conj().T)/2
    Ginv=np.linalg.pinv(G,rcond=1e-10)
    np.save('n7_w1_G.npy',G); np.save('n7_w1_Ginv.npy',Ginv)
    print('Gram cond %.2e; done t=%.0f'%(np.linalg.cond(G),time.time()-t0),flush=True)

def run(niter=3000):
    t0=time.time()
    with open('n7_setup.pkl','rb') as f: S=pickle.load(f)
    blocks=S['blocks']; n=len(blocks); mvals=[b[2] for b in blocks]
    off=np.zeros(n+1,dtype=np.int64)
    for i in range(n): off[i+1]=off[i]+mvals[i]*mvals[i]
    N=int(off[-1])
    def flat(bl): return np.concatenate([b.ravel() for b in bl])
    def unflat(x): return [x[off[i]:off[i+1]].reshape(mvals[i],mvals[i]) for i in range(n)]
    with open('n7_pint.pkl','rb') as f: Praw=pickle.load(f)['Pint']
    pfx=os.environ.get('W1_PREFIX','n7_w1')
    b=np.load(pfx+'_b.npy'); Ginv=np.load(pfx+'_Ginv.npy')
    iz=np.load(pfx+'_ineq.npz'); In=iz['r']; Bin=iz['b']
    M=b.shape[0]
    Eq=np.memmap(pfx+'_rows.dat',dtype=np.complex128,mode='r',shape=(M,N))
    B=32
    def apply_Eq(x):
        r=np.empty(M,dtype=complex)
        for i0 in range(0,M,B):
            A=np.array(Eq[i0:min(i0+B,M)])
            r[i0:i0+A.shape[0]]=A@x
        return r
    def apply_EqT(v):
        d=np.zeros(N,dtype=complex)
        for i0 in range(0,M,B):
            A=np.array(Eq[i0:min(i0+B,M)])
            vv=v[i0:i0+A.shape[0]]
            d+=np.conj(A.T@np.conj(vv))
        return d
    Pclean=[]
    for i in range(n):
        P=(Praw[i]+Praw[i].conj().T)/2
        w,V=np.linalg.eigh(P)
        Pclean.append((V*(w>0.5))@V.conj().T)
    x=np.load(os.environ.get('W1_START','n7_pocs_purezero_solution.npy'))
    ckpt=pfx+'_gram_ckpt.npy'
    if os.environ.get('W1_RESUME')=='1' and os.path.exists(ckpt):
        x=np.load(ckpt); print('resumed',flush=True)
    def proj_aff(x):
        r=apply_Eq(x)-b
        return x-apply_EqT(Ginv@r)
    def proj_ineq(x):
        for k in range(In.shape[0]):
            val=float(np.real(In[k]@x))
            if val<Bin[k]: x=x+(Bin[k]-val)*In[k].conj()
        return x
    def proj_psd(x):
        out=[]
        for Bm in unflat(x):
            Bm=(Bm+Bm.conj().T)/2
            w,V=np.linalg.eigh(Bm); w=np.maximum(w,0.0)
            out.append((V*w)@V.conj().T)
        return flat(out)
    def proj_supp(x):
        bl=unflat(x); out=[]
        for i in range(n):
            Bm=bl[i]
            out.append(Bm-Pclean[i]@Bm-Bm@Pclean[i]+Pclean[i]@Bm@Pclean[i])
        return flat(out)
    def report(it):
        bl=unflat(x)
        r=np.max(np.abs(apply_Eq(x)-b))
        vi=float(np.min((In@x-Bin).real))
        mi=min(float(np.min(np.linalg.eigvalsh((Bm+Bm.conj().T)/2))) for Bm in bl)
        sup=np.sqrt(sum(np.linalg.norm(Pclean[i]@bl[i])**2 for i in range(n))/sum(np.linalg.norm(bl[i])**2 for i in range(n)))
        print('it %d: joint eq %.2e ineq %.2e mineig %.2e supp %.2e t=%.0f'%(it,r,vi,mi,sup,time.time()-t0),flush=True)
        return r,vi,mi,sup
    report(0)
    for it in range(1,niter+1):
        x=proj_aff(x); x=proj_ineq(x); x=proj_psd(x); x=proj_supp(x)
        if it%5==0:
            r,vi,mi,sup=report(it)
            if it%25==0: np.save(ckpt,x)
            if r<1e-7 and vi>-1e-8 and mi>-1e-7:
                print('FEASIBLE at it %d'%it,flush=True)
                np.save(pfx+'_gram_solution.npy',x); break
    else:
        np.save(pfx+'_gram_partial.npy',x); print('not converged; partial saved',flush=True)
    print('done t=%.0f'%(time.time()-t0))

if __name__=='__main__':
    mode=sys.argv[1] if len(sys.argv)>1 else 'build'
    if mode=='build': build()
    else: run(int(sys.argv[2]) if len(sys.argv)>2 else 3000)
