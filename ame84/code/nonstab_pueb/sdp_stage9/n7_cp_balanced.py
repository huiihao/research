"""Chambolle-Pock feasibility in BALANCED EIGENCOORDINATES (n=7, f1 level).

After the eigenfactorization S = W Lambda W^{-1} (S = Sym^7(U) as a map),
use c~ = Lambda^{-1/2} E^{-1} c, so the transformed forward map is

    T~ = B D_b^{-1} E Lambda^{1/2},        ||T~|| ~ 53 (power iteration),

in place of ||T|| >= 4.3e6.  The f1 constraint becomes
c~ = P~ c~ with P~ = Lambda^{-1/2} E^{-1} P E Lambda^{1/2} (mild
obliqueness on the W1 point), and proj_K (affine Gram R1+W1, PSD,
support) is computed by Dykstra.

Usage: python n7_cp_balanced.py [NITER]
"""
import numpy as np, pickle, time, sys, os
sys.path.insert(0,'.')
from n7_fast_map import FastMap7
from n7_subst_stable import StableSubst7
from math import factorial

def main(niter=100):
    t0=time.time()
    with open('n7_setup.pkl','rb') as f: S=pickle.load(f)
    blocks=S['blocks']; n=len(blocks); mvals=[b[2] for b in blocks]
    off=np.zeros(n+1,dtype=np.int64)
    for i in range(n): off[i+1]=off[i]+mvals[i]*mvals[i]
    N=int(off[-1])
    def flat(bl): return np.concatenate([b.ravel() for b in bl])
    def unflat(x): return [x[off[i]:off[i+1]].reshape(mvals[i],mvals[i]) for i in range(n)]
    with open('n7_pint.pkl','rb') as f: Praw=pickle.load(f)['Pint']
    pfx='n7_w1'
    b=np.load(pfx+'_b.npy'); Ginv=np.load(pfx+'_Ginv.npy')
    iz=np.load(pfx+'_ineq.npz'); In=iz['r']; Bin=iz['b']
    Mrows=b.shape[0]
    Eq=np.memmap(pfx+'_rows.dat',dtype=np.complex128,mode='r',shape=(Mrows,N))
    BATCH=32
    def apply_Eq(x):
        r=np.empty(Mrows,dtype=complex)
        for i0 in range(0,Mrows,BATCH):
            A=np.array(Eq[i0:min(i0+BATCH,Mrows)]); r[i0:i0+A.shape[0]]=A@x
        return r
    def apply_EqT(v):
        d=np.zeros(N,dtype=complex)
        for i0 in range(0,Mrows,BATCH):
            A=np.array(Eq[i0:min(i0+BATCH,Mrows)]); vv=v[i0:i0+A.shape[0]]
            d+=np.conj(A.T@np.conj(vv))
        return d
    Pclean=[]
    for i in range(n):
        P=(Praw[i]+Praw[i].conj().T)/2
        w,V=np.linalg.eigh(P); Pclean.append((V*(w>0.5))@V.conj().T)
    x0=np.load('n7_w1_gram_solution.npy')
    # ---- transforms ----
    Bv=np.load('n4_wedderburn_basis.npz'); Vloc=Bv['V']; U=np.linalg.inv(Vloc)
    F=FastMap7(); mults=F.mults; marr=np.array(mults)
    ords=np.array([factorial(7)//np.prod([factorial(m.count(t)) for t in set(m)]) for m in mults],dtype=float)
    w,W=np.linalg.eig(U); Winv=np.linalg.inv(W)
    Et=StableSubst7(W.T); Eit=StableSubst7(Winv.T)
    Si=StableSubst7(np.linalg.inv(U.T))
    pw=np.prod(w[marr]**0.5,axis=1)
    def lam_p(c): return c*pw
    def lam_m(c): return c/pw
    def lam_p_adj(c): return c*np.conj(pw)
    Z=np.load('n7_f1_perm.npz'); perm=Z['perm']; phase=Z['phase']
    def Pmap(c):
        out=np.empty_like(c); out[perm]=phase*c; return out
    def Pt(c):   # P~ = Lambda^{-1/2} E^{-1} P E Lambda^{1/2}
        return lam_m(Eit.apply(Pmap(Et.apply(lam_p(c)))))
    def Tt(c):   return F.apply_Bb(Et.apply(lam_p(c))/ords)
    def Tt_adj(x): return lam_p_adj(Et.apply_adjoint(F.apply_Bb_adjoint(x)/ords))
    def proj_Wt(c): return (c+Pt(c))/2
    # ---- proj_K via Dykstra ----
    def proj_aff(x):
        r=apply_Eq(x)-b
        return x-apply_EqT(Ginv@r)
    def proj_psd(x):
        out=[]
        for Bm in unflat(x):
            Bm=(Bm+Bm.conj().T)/2
            ev,V=np.linalg.eigh(Bm); ev=np.maximum(ev,0.0)
            out.append((V*ev)@V.conj().T)
        return flat(out)
    def proj_supp(x):
        bl=unflat(x); out=[]
        for i in range(n):
            Bm=bl[i]
            out.append(Bm-Pclean[i]@Bm-Bm@Pclean[i]+Pclean[i]@Bm@Pclean[i])
        return flat(out)
    def proj_K(x,nsweep=3):
        pA=np.zeros_like(x); pP=np.zeros_like(x); pS=np.zeros_like(x)
        y=x
        for _ in range(nsweep):
            z=y+pA; yA=proj_aff(z); pA=z-yA
            z=yA+pP; yP=proj_psd(z); pP=z-yP
            z=yP+pS; yS=proj_supp(z); pS=z-yS
            y=yS
        return y
    # ---- initial point ----
    c0=Si.apply(ords*F.apply_Bb_inv(x0))/ords
    ctil0=lam_m(Eit.apply(c0))
    # consistent start: project to fix(P~), then x = T~ c~ (primal=dual)
    ctil=proj_Wt(ctil0); cbar=ctil.copy(); x=Tt(ctil)
    # ---- norm estimate for T~ ----
    u=np.random.default_rng(0).standard_normal(N)+1j*np.random.default_rng(1).standard_normal(N); u/=np.linalg.norm(u)
    L=0.0
    for _ in range(4):
        v=Tt(u); w2=Tt_adj(v); L=max(L,np.linalg.norm(v)); u=w2/np.linalg.norm(w2)
    L=max(L,60.0)
    sigma=tau=0.9/L
    print('L=%.2e sigma=tau=%.3e t=%.0f'%(L,sigma,time.time()-t0),flush=True)
    ckpt='n7_cp_balanced_ckpt.npz'
    if os.environ.get('CP_RESUME')=='1' and os.path.exists(ckpt):
        z=np.load(ckpt); ctil=z['ctil']; cbar=z['cbar']; x=z['x']; print('resumed',flush=True)
    def report(it):
        xc=Tt(ctil)
        res=np.linalg.norm(x-xc)/max(np.linalg.norm(x),1e-30)
        # dual-variable checks
        r=np.max(np.abs(apply_Eq(x)-b))
        bl=unflat(x)
        mi=min(float(np.min(np.linalg.eigvalsh((Bm+Bm.conj().T)/2))) for Bm in bl)
        # PRIMAL checks on xc = T~ c~
        rp=np.max(np.abs(apply_Eq(xc)-b))
        blp=unflat(xc)
        mip=min(float(np.min(np.linalg.eigvalsh((Bm+Bm.conj().T)/2))) for Bm in blp)
        supp=np.sqrt(sum(np.linalg.norm(Pclean[i]@blp[i])**2 for i in range(n))/sum(np.linalg.norm(blp[i])**2 for i in range(n)))
        f1=np.linalg.norm(ctil-Pt(ctil))/max(np.linalg.norm(ctil),1e-30)
        print('it %d: rank %.2e | dual eq %.2e mieig %.2e | PRIMAL eq %.2e mineig %.2e supp %.2e | f1 %.2e |x|=%.2e |ct|=%.2e t=%.0f'%(
            it,res,r,mi,rp,mip,supp,f1,np.linalg.norm(x),np.linalg.norm(ctil),time.time()-t0),flush=True)
        return rp,mip,supp,res,f1
    report(0)
    for it in range(1,niter+1):
        x=proj_K(x+sigma*Tt(cbar))
        cn=proj_Wt(ctil-tau*Tt_adj(x))
        cbar=2*cn-ctil; ctil=cn
        if it%5==0:
            r,mi,sup,res,f1=report(it)
            if it%25==0: np.savez(ckpt,ctil=ctil,cbar=cbar,x=x)
            if r<1e-6 and mi>-1e-8 and sup<1e-5 and res<1e-3 and f1<1e-3:
                print('FEASIBLE at it %d'%it,flush=True); np.savez('n7_cp_balanced_solution.npz',ctil=ctil,x=x); break
    else:
        np.savez('n7_cp_balanced_partial.npz',ctil=ctil,cbar=cbar,x=x); print('partial saved',flush=True)
    print('done t=%.0f'%(time.time()-t0))

if __name__=='__main__':
    main(int(sys.argv[1]) if len(sys.argv)>1 else 100)
