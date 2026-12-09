"""Split-dual Chambolle-Pock in balanced eigencoordinates (n=7, f1 level).

Avoids the inexact Dykstra prox by giving each constraint set its own dual:
  K_A = affine (R1+W1 Gram rows),  K_P = PSD (blockwise),
  K_S = support (P_int x = 0).

Iteration:
  yA <- proj_A(yA + s T~ cbar)
  yP <- proj_PSD(yP + s T~ cbar)
  yS <- proj_S(yS + s T~ cbar)
  c  <- proj_W~(c - t T~^dag (yA+yP+yS))
  cbar <- 2c - c_old
with s=t=STEP and STEP^2 ||T~||^2 * 3 < 1.  ||T~|| ~ 57.5.

Reports the PRIMAL point x=T~c and the three dual-consensus residuals.
Usage: python n7_cp_split.py [NITER]
"""
import numpy as np, pickle, time, sys, os
sys.path.insert(0,'.')
from n7_fast_map import FastMap7
from n7_subst_stable import StableSubst7
from math import factorial

def main(niter=200, step_frac=0.29):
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
    Mrows=b.shape[0]
    Eq=np.memmap(pfx+'_rows.dat',dtype=np.complex128,mode='r',shape=(Mrows,N)); BATCH=32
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
    Bv=np.load('n4_wedderburn_basis.npz'); U=np.linalg.inv(Bv['V'])
    F=FastMap7(); mults=F.mults; marr=np.array(mults)
    ords=np.array([factorial(7)//np.prod([factorial(m.count(t)) for t in set(m)]) for m in mults],dtype=float)
    w,W=np.linalg.eig(U); Winv=np.linalg.inv(W)
    Et=StableSubst7(W.T); Eit=StableSubst7(Winv.T)
    Si=StableSubst7(np.linalg.inv(U.T))
    pw=np.prod(w[marr]**0.5,axis=1)
    def lam_p(c): return c*pw
    Z=np.load('n7_f1_perm.npz'); perm=Z['perm']; phase=Z['phase']
    def Pmap(c):
        out=np.empty_like(c); out[perm]=phase*c; return out
    def Pt(c): return Eit.apply(Pmap(Et.apply(lam_p(c))))/pw
    def proj_Wt(c): return (c+Pt(c))/2
    def Tt(c):   return F.apply_Bb(Et.apply(lam_p(c))/ords)
    def Tt_adj(x): return Et.apply_adjoint(F.apply_Bb_adjoint(x)/ords)*np.conj(pw)
    def proj_A(x):
        r=apply_Eq(x)-b
        return x-apply_EqT(Ginv@r)
    def proj_PSD(x):
        out=[]
        for Bm in unflat(x):
            Bm=(Bm+Bm.conj().T)/2
            ev,V=np.linalg.eigh(Bm); ev=np.maximum(ev,0.0)
            out.append((V*ev)@V.conj().T)
        return flat(out)
    def proj_S(x):
        bl=unflat(x); out=[]
        for i in range(n):
            Bm=bl[i]
            out.append(Bm-Pclean[i]@Bm-Bm@Pclean[i]+Pclean[i]@Bm@Pclean[i])
        return flat(out)
    # consistent start
    c0=Si.apply(ords*F.apply_Bb_inv(x0))/ords
    ctil=proj_Wt(Eit.apply(c0)/pw); cbar=ctil.copy()
    xinit=Tt(ctil)
    yA=xinit.copy(); yP=xinit.copy(); yS=xinit.copy()
    L=57.5; step=step_frac/L
    print('L=%.2f step=%.3e frac=%.2f t=%.0f'%(L,step,step_frac,time.time()-t0),flush=True)
    ckpt='n7_cp_split_ckpt.npz'
    if os.environ.get('CP_RESUME')=='1' and os.path.exists(ckpt):
        z=np.load(ckpt); ctil=z['c']; cbar=z['cbar']; yA=z['yA']; yP=z['yP']; yS=z['yS']; print('resumed',flush=True)
    def report(it):
        xp=Tt(ctil)
        rp=np.max(np.abs(apply_Eq(xp)-b))
        blp=unflat(xp)
        mip=min(float(np.min(np.linalg.eigvalsh((Bm+Bm.conj().T)/2))) for Bm in blp)
        supp=np.sqrt(sum(np.linalg.norm(Pclean[i]@blp[i])**2 for i in range(n))/sum(np.linalg.norm(blp[i])**2 for i in range(n)))
        f1=np.linalg.norm(ctil-Pt(ctil))/max(np.linalg.norm(ctil),1e-30)
        ca=np.linalg.norm(yA-xp)/max(np.linalg.norm(xp),1e-30)
        cp=np.linalg.norm(yP-xp)/max(np.linalg.norm(xp),1e-30)
        cs=np.linalg.norm(yS-xp)/max(np.linalg.norm(xp),1e-30)
        print('it %d: PRIMAL eq %.2e mineig %.2e supp %.2e f1 %.2e | cons A %.2e P %.2e S %.2e | |xp|=%.2e |c|=%.2e t=%.0f'%(
            it,rp,mip,supp,f1,ca,cp,cs,np.linalg.norm(xp),np.linalg.norm(ctil),time.time()-t0),flush=True)
        return rp,mip,supp,f1,max(ca,cp,cs)
    report(0)
    for it in range(1,niter+1):
        tc=Tt(cbar)
        yA=proj_A(yA+step*tc)
        yP=proj_PSD(yP+step*tc)
        yS=proj_S(yS+step*tc)
        cn=proj_Wt(ctil-step*Tt_adj(yA+yP+yS))
        cbar=2*cn-ctil; ctil=cn
        if it%5==0:
            rp,mip,supp,f1,cons=report(it)
            if it%25==0: np.savez(ckpt,c=ctil,cbar=cbar,yA=yA,yP=yP,yS=yS)
            if rp<1e-6 and mip>-1e-8 and supp<1e-5 and f1<1e-6 and cons<1e-3:
                print('FEASIBLE at it %d'%it,flush=True); np.savez('n7_cp_split_solution.npz',c=ctil,cbar=cbar); break
    else:
        np.savez('n7_cp_split_partial.npz',c=ctil,cbar=cbar,yA=yA,yP=yP,yS=yS); print('partial saved',flush=True)
    print('done t=%.0f'%(time.time()-t0))

if __name__=='__main__':
    main(int(sys.argv[1]) if len(sys.argv)>1 else 200, float(sys.argv[2]) if len(sys.argv)>2 else 0.29)
