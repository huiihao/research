"""Memory-lean POCS for R1 + all 364 weight-1 pure-zero orbit constraints.

Difference from n7_pocs_w1.py: the 646 Hermitian orbit rows are NOT assembled
into a large dense matrix and their Gram matrix is NOT formed.  Instead each
orbit element is read from the memory-mapped n7_w1_orbits.npy (one element at
a time) and the constraint is enforced by an individual hyperplane projection
in a cyclic sweep.  Memory stays around the R1 machinery (~0.5-1 GB).

Usage:
  python n7_pocs_w1_lean.py selftest     # tiny synthetic validation only
  python n7_pocs_w1_lean.py run [NITER]  # the real run (large; ask first)

Self-test builds a small random Hermitian-block system with the same flat
conventions, applies the hyperplane projections, and checks that the
constraint residuals decrease and Hermiticity is preserved.
"""
import numpy as np, itertools, time, pickle, sys
from math import factorial

# ---------------- shared block/flat machinery (from n7_pocs_w1) -------------
def make_offsets(mvals):
    off=np.zeros(len(mvals)+1,dtype=np.int64)
    for i,m in enumerate(mvals): off[i+1]=off[i]+m*m
    return off
def flat(bl): return np.concatenate([b.ravel() for b in bl])
def unflat(x,offsets,mvals):
    return [x[offsets[i]:offsets[i+1]].reshape(mvals[i],mvals[i]) for i in range(len(mvals))]
def hermitian_parts(Eo):
    return [(Eo[i]+Eo[i].conj().T)/2 for i in range(len(Eo))], \
           [(Eo[i]-Eo[i].conj().T)/(2j) for i in range(len(Eo))]
def hyperplane_project(x,g):
    # project x onto {<g,x>=0} with the update x -= (conj(g).x)/||g||^2 * g
    val=np.vdot(g,x)          # conj(g) . x
    n2=np.vdot(g,g).real
    if n2>0 and abs(val.real)>0:
        x=x-(val.real/n2)*g
    return x

def selftest():
    rng=np.random.default_rng(0)
    n=6; mvals=[3,2,2,2,2]
    offsets=make_offsets(mvals); N=int(offsets[-1])
    # random Hermitian "solution" constraints: elements E_o with known blocks
    Eos=[]
    for _ in range(8):
        Eo=[]
        for m in mvals:
            A=rng.standard_normal((m,m))+1j*rng.standard_normal((m,m))
            Eo.append((A+A.conj().T)/2)
        Eos.append(Eo)
    x=flat([np.zeros((m,m),dtype=complex) for m in mvals])
    # add some Hermitian noise
    x=x+flat([ (lambda A:(A+A.conj().T)/2)(rng.standard_normal((m,m))+1j*rng.standard_normal((m,m))) for m in mvals])
    def res(x):
        out=[]
        for Eo in Eos:
            Hre,Him=hermitian_parts(Eo)
            out.append(abs(np.vdot(flat(Hre),x)))
            out.append(abs(np.vdot(flat(Him),x)))
        return np.array(out)
    r0=res(x)
    for sweep in range(50):
        for Eo in Eos:
            Hre,Him=hermitian_parts(Eo)
            x=hyperplane_project(x,flat(Hre))
            gim=flat(Him)
            if np.linalg.norm(gim)>1e-12: x=hyperplane_project(x,gim)
        if sweep%10==0:
            print('sweep',sweep,'max residual %.3e'%res(x).max(),flush=True)
    r1=res(x)
    herm=max(np.linalg.norm(B-B.conj().T) for B in unflat(x,offsets,mvals))
    print('selftest: residual %.3e -> %.3e ; Hermiticity %.2e'%(r0.max(),r1.max(),herm),flush=True)
    assert r1.max()<1e-8 and herm<1e-10
    print('SELFTEST OK')
    return

def real_run(niter=3000):
    t0=time.time()
    with open('n7_setup.pkl','rb') as f: S=pickle.load(f)
    blocks=S['blocks']; dvals=np.array([b[3] for b in blocks]); n_total=S['n_total']
    with open('n7_elements.pkl','rb') as f: E=pickle.load(f)
    letter_orbits=E['letter_orbits']; M0=E['M0']; M2=E['M2']; D=E['D']; C4=E['C4']
    with open('n7_pint.pkl','rb') as f: Praw=pickle.load(f)['Pint']
    n=len(blocks); mvals=[b[2] for b in blocks]
    offsets=make_offsets(mvals); N=int(offsets[-1])
    H=np.load('n7_w1_orbits.npy',mmap_mode='r')   # disk-backed, no 1 GB RAM
    def blk_sum(aa,bb): return [aa[i]-bb[i] for i in range(n)]
    def blk_scale(aa,c): return [c*aa[i] for i in range(n)]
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
    Eq=[]; Beq=[]; In=[]; Bin=[]
    for M,rhs,kind in rows:
        Hre,Him=hermitian_parts(M)
        h=flat([Hre[i].conj() for i in range(n)])
        if kind=='eq':
            Eq.append(h); Beq.append(rhs)
            if sum(np.linalg.norm(H) for H in Him)>1e-12:
                Eq.append(flat([Him[i].conj() for i in range(n)])); Beq.append(0.0)
        else:
            In.append(h); Bin.append(rhs)
    Eq=np.array(Eq); Beq=np.array(Beq); In=np.array(In); Bin=np.array(Bin)
    nE=np.linalg.norm(Eq,axis=1); keep=nE>1e-10
    Eq=Eq[keep]; Beq=Beq[keep]; nE=nE[keep]; Eq/=nE[:,None]; Beq/=nE
    nI=np.linalg.norm(In,axis=1); keepI=nI>1e-10
    In=In[keepI]; Bin=Bin[keepI]; nI=nI[keepI]; In/=nI[:,None]; Bin/=nI
    print('R1 rows: %d eq %d ineq; t=%.0f'%(Eq.shape[0],In.shape[0],time.time()-t0),flush=True)
    Gram=Eq@Eq.conj().T; Ginv=np.linalg.pinv(Gram,rcond=1e-10)
    Pclean=[]
    for i in range(n):
        P=(Praw[i]+Praw[i].conj().T)/2
        w,V=np.linalg.eigh(P)
        Pclean.append((V*(w>0.5))@V.conj().T)
    x=np.load('n7_pocs_purezero_solution.npy')
    import os
    ckpt='n7_pocs_w1_lean_ckpt.npy'
    if os.environ.get('W1_RESUME','0')=='1' and os.path.exists(ckpt):
        x=np.load(ckpt); print('resumed from checkpoint',flush=True)
    elif os.environ.get('W1_RESUME','0')=='1' and os.path.exists('n7_pocs_w1_lean_partial.npy'):
        x=np.load('n7_pocs_w1_lean_partial.npy'); print('resumed from partial',flush=True)
    def proj_aff(x):
        r=Eq@x-Beq
        return x-Eq.conj().T@(Ginv@r)
    def proj_ineq(x):
        for k in range(In.shape[0]):
            val=float(np.real(In[k]@x))
            if val<Bin[k]: x=x+(Bin[k]-val)*In[k].conj()
        return x
    def proj_psd(x):
        out=[]
        for B in unflat(x,offsets,mvals):
            B=(B+B.conj().T)/2
            w,V=np.linalg.eigh(B); w=np.maximum(w,0.0)
            out.append((V*w)@V.conj().T)
        return flat(out)
    def proj_supp(x):
        bl=unflat(x,offsets,mvals); out=[]
        for i in range(n):
            B=bl[i]
            out.append(B-Pclean[i]@B-B@Pclean[i]+Pclean[i]@B@Pclean[i])
        return flat(out)
    def orbit_sweep(x):
        maxv=0.0
        for oi in range(H.shape[0]):
            Eo=unflat(np.conj(np.array(H[oi])),offsets,mvals)
            Hre,Him=hermitian_parts(Eo)
            g=flat(Hre); x=hyperplane_project(x,g)
            gi=flat(Him)
            if np.linalg.norm(gi)>1e-12: x=hyperplane_project(x,gi)
        return x
    def report(it):
        bl=unflat(x,offsets,mvals)
        r=np.max(np.abs(Eq@x-Beq))
        vi=float(np.min((In@x-Bin).real))
        mi=min(float(np.min(np.linalg.eigvalsh((B+B.conj().T)/2))) for B in bl)
        sup=np.sqrt(sum(np.linalg.norm(Pclean[i]@bl[i])**2 for i in range(n))/sum(np.linalg.norm(bl[i])**2 for i in range(n)))
        print('it %d: R1eq %.2e ineq %.2e mineig %.2e supp %.2e t=%.0f'%(it,r,vi,mi,sup,time.time()-t0),flush=True)
        return r,vi,mi,sup
    report(0)
    for it in range(1,niter+1):
        x=proj_aff(x)
        x=orbit_sweep(x)
        x=proj_ineq(x); x=proj_psd(x); x=proj_supp(x)
        if it%5==0:
            r,vi,mi,sup=report(it)
            if it%25==0: np.save('n7_pocs_w1_lean_ckpt.npy',x)
            if r<1e-7 and vi>-1e-8 and mi>-1e-7:
                print('FEASIBLE at it %d'%it,flush=True)
                np.save('n7_pocs_w1_solution.npy',x)
                break
    else:
        np.save('n7_pocs_w1_lean_partial.npy',x)
        print('not converged; partial saved',flush=True)
    print('done t=%.0f'%(time.time()-t0))

if __name__=='__main__':
    mode=sys.argv[1] if len(sys.argv)>1 else 'selftest'
    if mode=='selftest':
        selftest()
    else:
        niter=int(sys.argv[2]) if len(sys.argv)>2 else 3000
        real_run(niter)
