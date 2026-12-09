"""Generic ground-truth block extraction for the n=2 orbital algebra, with
fast component coordinates from the structure constants (no 256x256 products).

For component q: coords_i = e_q E_i e_q via two multiplications with Cst.
Then component basis, multiplication table, minimal idempotent, left ideal W,
and B_all[j] (m x m).  For conjugate pairs also solves the conjugation matrix
J with B_q(E_i) J = J conj(B_qbar(E_i)) for all i.
"""
import numpy as np, time
t0=time.time()
Cst=np.load('gt_Cst.npy'); Ecoef=np.load('gt_center_idem.npy')
O=Cst.shape[0]

def extract(q):
    # coords_i = e_q E_i e_q
    p1=np.einsum('a,aik->ik',Ecoef[q],Cst)          # e_q E_i
    coords=np.einsum('ij,b,jbk->ik',p1,Ecoef[q],Cst)
    U,S,Vh=np.linalg.svd(coords,full_matrices=False)
    m2=int(np.sum(S>1e-6)); m=int(round(m2**0.5))
    Bc=Vh[:m2]
    mst=np.einsum('ai,bj,ijk->abk',Bc,Bc,Cst)
    mst=np.einsum('abk,ck->abc',mst,Bc)
    beta=Bc@Ecoef[q]
    def clusters(w,tol=1e-6):
        used=[False]*len(w); reps=[]
        for i in range(len(w)):
            if used[i]: continue
            grp=[j for j in range(len(w)) if abs(w[j]-w[i])<tol]
            for j in grp: used[j]=True
            reps.append(np.mean(w[grp]))
        return np.array(reps)
    rng=np.random.default_rng(0); best=None
    for trial in range(40):
        r=rng.standard_normal(m2)
        L=np.einsum('c,cba->ab',r,mst)
        w=np.linalg.eigvals(L); reps=clusters(w)
        if len(reps)<2: sep=0.0
        else:
            dd=np.abs(np.subtract.outer(reps,reps))+np.eye(len(reps)); sep=float(np.min(dd))
        if best is None or sep>best[0]: best=(sep,r,L,reps)
    sep,r,L,reps=best
    P=np.eye(m2,dtype=complex)
    for mu in reps:
        if abs(mu-reps[0])<1e-9: continue
        P=P@(L-mu*np.eye(m2))/(reps[0]-mu)
    f=P@beta
    fres=np.linalg.norm(np.einsum('a,b,abc->c',f,f,mst)-f)
    v_bc=np.einsum('b,abc->ac',f,mst)
    v_full=np.einsum('ac,ck->ak',v_bc,Bc)
    U2,S2,Vh2=np.linalg.svd(v_full,full_matrices=False)
    W=Vh2[:m]
    def block(qcoef):
        p=np.einsum('i,bl,ilk->bk',qcoef,W,Cst)
        return W.conj()@p.T
    B_all=np.array([block(np.eye(O)[j]) for j in range(O)])
    # multiplicativity
    err=0.0
    for j in range(O):
        for k in range(O):
            Bl=np.einsum('q,qab->ab',Cst[j,k],B_all)
            err=max(err,np.linalg.norm(B_all[j]@B_all[k]-Bl))
    return dict(q=q,m=m,m2=m2,sep=sep,fres=fres,dimideal=int(np.sum(S2>1e-6)),
                err=err,W=W,B_all=B_all)

def conj_matrix(qa,qb):
    """Solve B_a(E_i) J = J conj(B_b(E_i)) for all i (stacked nullspace)."""
    Ba=extract(qa); Bb=extract(qb)
    m=Ba['m']; B1=Ba['B_all']; B2=Bb['B_all']
    rows=[]
    for i in range(O):
        # (B1 J - J conj(B2)): unknown J (m x m) flattened row-major
        A=np.kron(np.eye(m),B1[i])-np.kron(np.conj(B2[i]).T,np.eye(m))
        rows.append(A)
    A=np.vstack(rows)
    U,S,Vh=np.linalg.svd(A,full_matrices=False)
    rank=int(np.sum(S>1e-6)); null=Vh[rank:].conj().T
    nullity=null.shape[1]
    J=null[:,0].reshape((m,m)) if nullity>0 else None
    resid=np.linalg.norm(A@(J.ravel())) if J is not None else None
    return Ba,Bb,J,rank,nullity,resid

if __name__=='__main__':
    real_q=[13,14,15]
    out={}
    for q in real_q:
        r=extract(q)
        print('q',q,'m',r['m'],'dimideal',r['dimideal'],'fres %.1e'%r['fres'],
              'mult %.1e'%r['err'],flush=True)
        out['q%d'%q]=r
    np.savez('gt_n2_blocks_realq.npz',
             **{('W%d'%q):out['q%d'%q]['W'] for q in real_q},
             **{('B%d'%q):out['q%d'%q]['B_all'] for q in real_q})
    pairs=[(1,2),(5,6),(9,10),(11,12)]
    for qa,qb in pairs:
        try:
            Ba,Bb,J,rank,nullity,resid=conj_matrix(qa,qb)
            print('pair',qa,qb,'m',Ba['m'],'rank',rank,'nullity',nullity,
                  'resid %.1e'%resid,'detJ',np.linalg.det(J) if J is not None else None,flush=True)
            np.savez('gt_n2_pair_%d_%d.npz'%(qa,qb), Wa=Ba['W'],Wb=Bb['W'],
                     Ba=Ba['B_all'],Bb=Bb['B_all'],J=J)
        except Exception as e:
            print('pair',qa,qb,'failed',type(e).__name__,e,flush=True)
    print('done t',round(time.time()-t0,1))
