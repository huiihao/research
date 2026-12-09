"""Row-space CG for the f1-constrained LINEAR system (n=7).

Solve min ||A T c - b||^2 over c in fix(P) (f1), P=(I+Pmap)/2 unitary.
Normal equations (794-dim, Hermitian PSD):
   G y = b,   G = A T P T^dag A^dag.
Each application: A^dag (apply_EqT), T^dag, P, T, A (apply_Eq).
A small Tikhonov term eps*||y||^2 stabilizes near-singular directions.

At the end: c = P T^dag A^dag y, x = T c; report affine residual,
block min eigenvalue, support leakage, f1 residual.

Usage: python n7_lin_cg.py [NITER]
"""
import numpy as np, pickle, time, sys, os
sys.path.insert(0,'.')
from n7_fast_map import FastMap7
from n7_subst_stable import StableSubst7
from math import factorial

def main(niter=200, eps=1e-14):
    t0=time.time()
    with open('n7_setup.pkl','rb') as f: S=pickle.load(f)
    blocks=S['blocks']; n=len(blocks); mvals=[b[2] for b in blocks]
    off=np.zeros(n+1,dtype=np.int64)
    for i in range(n): off[i+1]=off[i]+mvals[i]*mvals[i]
    N=int(off[-1])
    def unflat(x): return [x[off[i]:off[i+1]].reshape(mvals[i],mvals[i]) for i in range(n)]
    with open('n7_pint.pkl','rb') as f: Praw=pickle.load(f)['Pint']
    b=np.load('n7_w1_b.npy')
    Mrows=b.shape[0]
    Eq=np.memmap('n7_w1_rows.dat',dtype=np.complex128,mode='r',shape=(Mrows,N)); BATCH=32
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
    Bv=np.load('n4_wedderburn_basis.npz'); U=np.linalg.inv(Bv['V'])
    F=FastMap7(); mults=F.mults
    ords=np.array([factorial(7)//np.prod([factorial(m.count(t)) for t in set(m)]) for m in mults],dtype=float)
    Sf=StableSubst7(U.T)
    Z=np.load('n7_f1_perm.npz'); perm=Z['perm']; phase=Z['phase']
    def Pmap(c):
        out=np.empty_like(c); out[perm]=phase*c; return out
    def T(c): return F.apply_Bb(Sf.apply(ords*c)/ords)
    def Tadj(x): return ords*Sf.apply_adjoint(F.apply_Bb_adjoint(x)/ords)
    def Pf(c): return (c+Pmap(c))/2
    def G(y):
        v=Tadj(apply_EqT(y)); v=Pf(v); return apply_Eq(T(v))
    y=np.zeros(Mrows,dtype=complex)
    r=b.copy(); p=r.copy(); rs=np.vdot(r,r).real
    print('start |b|=%.3e eps=%.1e t=%.0f'%(np.linalg.norm(b),eps,time.time()-t0),flush=True)
    ckpt='n7_lin_cg_ckpt.npz'
    if os.environ.get('CG_RESUME')=='1' and os.path.exists(ckpt):
        z=np.load(ckpt); y=z['y']; r=z['r']; p=z['p']; rs=z['rs']; print('resumed',flush=True)
    for it in range(1,niter+1):
        Gp=G(p)+eps*p
        pGp=np.vdot(p,Gp).real
        if pGp<=0 or not np.isfinite(pGp):
            print('breakdown at it %d pGp=%.3e'%(it,pGp),flush=True); break
        alpha=rs/pGp
        y=y+alpha*p
        r=r-alpha*Gp
        rs_new=np.vdot(r,r).real
        if it%5==0:
            print('cg %d: |r|/|b|=%.2e t=%.0f'%(it,np.sqrt(rs_new)/np.linalg.norm(b),time.time()-t0),flush=True)
        if rs_new/np.vdot(b,b).real < 1e-16:
            print('converged at it %d'%it,flush=True); break
        beta=rs_new/rs; p=r+beta*p; rs=rs_new
    np.savez(ckpt,y=y,r=r,p=p,rs=rs)
    # primal point
    c=Pf(Tadj(apply_EqT(y)))
    x=T(c)
    rp=np.max(np.abs(apply_Eq(x)-b))
    bl=unflat(x)
    mi=min(float(np.min(np.linalg.eigvalsh((Bm+Bm.conj().T)/2))) for Bm in bl)
    sup=np.sqrt(sum(np.linalg.norm(Praw[i]@bl[i])**2 for i in range(n))/sum(np.linalg.norm(bl[i])**2 for i in range(n)))
    f1=np.linalg.norm(c-Pmap(c))/max(np.linalg.norm(c),1e-30)
    print('PRIMAL: affine max %.3e | mineig %.3e | support %.3e | f1 %.3e | |c|=%.3e |x|=%.3e'%(
        rp,mi,sup,f1,np.linalg.norm(c),np.linalg.norm(x)),flush=True)
    np.savez('n7_lin_cg_solution.npz',y=y,c=c,x=x)
    print('done t=%.0f'%(time.time()-t0))

if __name__=='__main__':
    main(int(sys.argv[1]) if len(sys.argv)>1 else 200)
