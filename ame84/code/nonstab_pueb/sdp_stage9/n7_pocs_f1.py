"""R1 + W1 + f1 POCS at n=7 (stable transform).

Starting point: n7_w1_gram_solution.npy (R1 + all 364 weight-1 zeros,
verified feasible).  Each iteration applies:
  affine (joint Gram R1+W1 rows) -> inequality (KL) -> PSD -> support
  -> f1 projection  x <- (x + U_block x)/2,  U_block = T P T^{-1},
with T the validated stable orbit<->block transform (FastMap7 +
StableSubst7) and P the phased f1 involution on orbit coefficients.

Usage: python n7_pocs_f1.py [NITER]
"""
import numpy as np, pickle, time, sys
sys.path.insert(0,'.')
from n7_fast_map import FastMap7
from n7_subst_stable import StableSubst7
from math import factorial

def main(niter=100):
    t0=time.time()
    with open('n7_setup.pkl','rb') as f: S=pickle.load(f)
    blocks=S['blocks']; n_total=S['n_total']
    n=len(blocks); mvals=[b[2] for b in blocks]
    off=np.zeros(n+1,dtype=np.int64)
    for i in range(n): off[i+1]=off[i]+mvals[i]*mvals[i]
    N=int(off[-1])
    def flat(bl): return np.concatenate([b.ravel() for b in bl])
    def unflat(x): return [x[off[i]:off[i+1]].reshape(mvals[i],mvals[i]) for i in range(n)]
    with open('n7_pint.pkl','rb') as f: Praw=pickle.load(f)['Pint']
    pfx='n7_w1'
    b=np.load(pfx+'_b.npy'); Ginv=np.load(pfx+'_Ginv.npy')
    iz=np.load(pfx+'_ineq.npz'); In=iz['r']; Bin=iz['b']
    M=b.shape[0]
    Eq=np.memmap(pfx+'_rows.dat',dtype=np.complex128,mode='r',shape=(M,N))
    B=32
    def apply_Eq(x):
        r=np.empty(M,dtype=complex)
        for i0 in range(0,M,B):
            A=np.array(Eq[i0:min(i0+B,M)]); r[i0:i0+A.shape[0]]=A@x
        return r
    def apply_EqT(v):
        d=np.zeros(N,dtype=complex)
        for i0 in range(0,M,B):
            A=np.array(Eq[i0:min(i0+B,M)]); vv=v[i0:i0+A.shape[0]]
            d+=np.conj(A.T@np.conj(vv))
        return d
    Pclean=[]
    for i in range(n):
        P=(Praw[i]+Praw[i].conj().T)/2
        w,V=np.linalg.eigh(P); Pclean.append((V*(w>0.5))@V.conj().T)
    x=np.load('n7_w1_gram_solution.npy')
    # ---- transform machinery ----
    Bv=np.load('n4_wedderburn_basis.npz'); Vloc=Bv['V']; Uloc=np.linalg.inv(Vloc)
    F=FastMap7()
    mults=F.mults
    ords=np.array([factorial(7)//np.prod([factorial(m.count(t)) for t in set(m)]) for m in mults],dtype=float)
    Sf=StableSubst7(Uloc.T); Si=StableSubst7(np.linalg.inv(Uloc.T))
    Z=np.load('n7_f1_perm.npz'); perm=Z['perm']; phase=Z['phase']
    def Pmap(c):
        out=np.empty_like(c); out[perm]=phase*c; return out
    def T_fwd(cL): return F.apply_Bb(Sf.apply(ords*cL)/ords)
    def T_inv(xb): return Si.apply(ords*F.apply_Bb_inv(xb))/ords
    def proj_f1(xb): return (xb+T_fwd(Pmap(T_inv(xb))))/2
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
    ckpt='n7_f1_ckpt.npy'
    import os
    if os.environ.get('F1_RESUME')=='1' and os.path.exists(ckpt):
        x=np.load(ckpt); print('resumed',flush=True)
    def report(it):
        bl=unflat(x)
        r=np.max(np.abs(apply_Eq(x)-b))
        vi=float(np.min((In@x-Bin).real)) if In.shape[0]>0 else 0.0
        mi=min(float(np.min(np.linalg.eigvalsh((Bm+Bm.conj().T)/2))) for Bm in bl)
        sup=np.sqrt(sum(np.linalg.norm(Pclean[i]@bl[i])**2 for i in range(n))/sum(np.linalg.norm(bl[i])**2 for i in range(n)))
        print('it %d: joint eq %.2e ineq %.2e mineig %.2e supp %.2e t=%.0f'%(it,r,vi,mi,sup,time.time()-t0),flush=True)
        return r,vi,mi,sup
    report(0)
    for it in range(1,niter+1):
        x=proj_aff(x); x=proj_ineq(x); x=proj_psd(x); x=proj_supp(x); x=proj_f1(x)
        if it%5==0:
            r,vi,mi,sup=report(it)
            if it%25==0: np.save(ckpt,x)
            if r<1e-7 and vi>-1e-8 and mi>-1e-7 and sup<1e-6:
                print('FEASIBLE at it %d'%it,flush=True)
                np.save('n7_f1_solution.npy',x); break
    else:
        np.save('n7_f1_partial.npy',x); print('not converged; partial saved',flush=True)
    print('done t=%.0f'%(time.time()-t0))

if __name__=='__main__':
    main(int(sys.argv[1]) if len(sys.argv)>1 else 100)
