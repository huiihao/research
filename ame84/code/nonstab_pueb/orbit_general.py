"""Generalised same-pair orbit search: W = U_s U_s' for a single-ququart unitary U
with four distinct 4th-root eigenvalues.

|Psi(p)> = p(W)|A>, p_r = p(r), |p_r|=1.  Same-side cuts stay max mixed.
At separating cuts M_T = sum_r p_r A_r(T); objective sum ||M M^dag - I/256||^2.
Runs U in {Z, X, XZ, XZ^2} for all 16 straddling pairs of the sparse state.
"""
import numpy as np
from itertools import combinations, product
from scipy.optimize import minimize
import time, sys

subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
dim=256; I=np.eye(dim)/dim
roots=np.array([1,1j,-1,-1j])

def flat(T,S):
    comp=[k for k in range(8) if k not in S]
    return T.transpose(list(S)+comp).reshape(dim,dim)

def embed(op,pos,n=4):
    mats=[np.eye(4)]*n; mats[pos]=op
    out=np.array([[1.0]])
    for X in mats: out=np.kron(out,X)
    return out

def devs(T):
    out=[]
    for S in subs:
        M=flat(T,S); rho=M@M.conj().T
        out.append((float(np.linalg.norm(rho-I)**2),S))
    out.sort(reverse=True); return out

def make_U(name):
    X=np.array([[1 if (a+1)%4==b else 0 for b in range(4)] for a in range(4)],dtype=complex)
    Z=np.diag([1,1j,-1,-1j]).astype(complex)
    if name=='Z': return Z
    if name=='X': return X
    if name=='XZ': return X@Z
    if name=='XZ2': return X@(Z@Z)
    raise ValueError(name)

def spectral(U):
    w,V=np.linalg.eig(U)
    # sort by root index 0..3
    idx=sorted(range(4),key=lambda j: int(round(np.angle(w[j])/(np.pi/2)))%4)
    w=w[idx]; V=V[:,idx]
    projs=[np.outer(V[:,j],V[:,j].conj()) for j in range(4)]
    lam=[w[j] for j in range(4)]
    return lam,projs

def class_matrices(M,T,s,sp,lam,projs,projsT):
    comp=[k for k in range(8) if k not in T]
    assert (s in T)!=(sp in T)
    rowp,colp=(s,sp) if s in T else (sp,s)
    rpos=list(T).index(rowp); cpos=comp.index(colp)
    Erow=[embed(projs[j],rpos) for j in range(4)]
    Ecol=[embed(projsT[m],cpos) for m in range(4)]
    A=[np.zeros((dim,dim),dtype=complex) for _ in range(4)]
    for j in range(4):
        for m in range(4):
            r=int(round(np.angle(lam[j]*lam[m])/(np.pi/2)))%4
            A[r]+=Erow[j]@M@Ecol[m]
    return A

def precompute(A,s,sp,sep,lam,projs,projsT):
    L=np.zeros((16,16),dtype=complex); h=np.zeros(16,dtype=complex)
    for T in sep:
        As=class_matrices(flat(A,T),T,s,sp,lam,projs,projsT)
        vs=[]
        for r in range(4):
            for q in range(4):
                G=As[r]@As[q].conj().T
                vs.append(G.reshape(-1)); h[r*4+q]+=np.trace(G)
        V=np.array(vs); L+=V.conj()@V.T
    return L,h

def phases_to_c(pv):
    return np.array([pv[r]*np.conj(pv[q]) for r in range(4) for q in range(4)])

def loss_form(pv,L,h,nsep):
    c=phases_to_c(pv)
    return float(np.real(np.conj(c)@L@c) - (2/256)*np.real(np.dot(c,h)) + nsep/256)

def make_state(A,s,sp,pvals,U):
    # sum_k c_k (U_s U_sp)^k |A>,  c_k = (1/4) sum_r p_r r^{-k}
    out=np.zeros_like(A); Wk=A.copy()
    for k in range(4):
        coef=sum(pvals[r]*(roots[r]**(-k)) for r in range(4))/4.0
        out+=coef*Wk
        Wk=apply_U(apply_U(Wk,s,U),sp,U)
    return out

def apply_U(T,p,U):
    n=4; perm=[p]+[k for k in range(8) if k!=p]; inv=np.argsort(perm)
    return (U@T.transpose(perm).reshape(4,-1)).reshape((4,)*8).transpose(inv)

if __name__=='__main__':
    name=sys.argv[1] if len(sys.argv)>1 else 'X'
    U=make_U(name); lam,projs=spectral(U); lamT,projsT=spectral(U.T)
    print('U',name,'eigs',lam)
    t0=time.time()
    A=np.load(r'D:/lefttosolve/oma-research/sparse1024.npy').reshape((4,)*8)
    A=A/np.linalg.norm(A)
    d0=devs(A); fail=d0[0][1]
    results=[]
    for s in fail:
        for sp in [p for p in range(8) if p not in fail]:
            sep=[T for T in subs if (s in T)!=(sp in T)]
            L,h=precompute(A,s,sp,sep,lam,projs,projsT); nsep=len(sep)
            def obj(phi):
                pv=np.array([np.exp(1j*phi[0]),np.exp(1j*phi[1]),np.exp(1j*phi[2]),1.0+0j])
                return loss_form(pv,L,h,nsep)
            best=(1e18,None)
            for q in product(range(4),repeat=3):
                ph=list(np.array(q)*np.pi/2); val=obj(ph)
                if val<best[0]: best=(val,ph)
            rng=np.random.default_rng(0)
            for _ in range(300):
                x0=np.array(best[1])+1.5*rng.standard_normal(3)
                r=minimize(obj,x0,method='Nelder-Mead',
                           options={'maxiter':2000,'xatol':1e-14,'fatol':1e-22})
                if r.fun<best[0]: best=(r.fun,list(r.x))
            pv=np.array([np.exp(1j*best[1][0]),np.exp(1j*best[1][1]),np.exp(1j*best[1][2]),1.0+0j])
            Psi=make_state(A,s,sp,pv,U); Psi=Psi/np.linalg.norm(Psi)
            dd=devs(Psi); tot=sum(v for v,S in dd)
            results.append((tot,best[0],s,sp,best[1],dd))
            print(f'{name} pair ({s},{sp}): form={best[0]:.6e} total={tot*256:.5f}/256 '
                  f'good={sum(1 for v,S in dd if v<1e-18)} worst={dd[0][1]}:{dd[0][0]*256:.4f}/256 '
                  f't={time.time()-t0:.0f}s',flush=True)
    results.sort(key=lambda r:r[0])
    b=results[0]
    print(f'{name} BEST pair',b[2],b[3],'total',b[0]*256,'/256 phases',b[4])
