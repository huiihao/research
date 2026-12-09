"""Exact 3-parameter search for a 4-branch Z-orbit AME(8,4) state.

|Psi(p)> = p(W)|A>,  W = Z_s Z_s',  p(x) = sum_k c_k x^k,  p_r = p(r) on the
four roots r of unity.  |p_r| constant => p(W) unitary => every cut not
separating s,s' stays exactly max mixed.

At a separating cut T:  X_T(p) = sum_r p_r A_r(T),  AME iff X X^dag = I/256.
Objective: sum_T || X_T X_T^dag - I/256 ||_F^2, minimised over the 3 phases.
Grams G_{rs}(T) = A_r A_s^dag are precomputed so each evaluation is cheap.

All 16 pairs (s in S, s' outside S) are tested; every phase optimum is checked
on the full state over all 35 cuts.
"""
import numpy as np
from itertools import combinations, product
from scipy.optimize import minimize

subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
dim=256; I=np.eye(dim)/dim
lam=np.array([1,1j,-1,-1j]); roots=[1,1j,-1,-1j]
def root_index(x):
    for k,l in enumerate(lam):
        if abs(x-l)<1e-9: return k
    raise ValueError(x)

def flat(T,S):
    comp=[k for k in range(8) if k not in S]
    return T.transpose(list(S)+comp).reshape(dim,dim)

def embed(op,pos,n=4):
    mats=[np.eye(4)]*n; mats[pos]=op
    out=np.array([[1.0]])
    for X in mats: out=np.kron(out,X)
    return out
proj=[np.diag((np.arange(4)==j).astype(float)) for j in range(4)]

def class_matrices(M,T,s,sp):
    comp=[k for k in range(8) if k not in T]
    assert (s in T) != (sp in T)
    rowp,colp=(s,sp) if s in T else (sp,s)
    rpos=list(T).index(rowp); cpos=comp.index(colp)
    Erow=[embed(proj[j],rpos) for j in range(4)]
    Ecol=[embed(proj[m],cpos) for m in range(4)]
    A=[np.zeros((dim,dim),dtype=complex) for _ in range(4)]
    for j in range(4):
        for m in range(4):
            A[root_index(lam[j]*lam[m])]+=Erow[j]@M@Ecol[m]
    return A

def devs(T):
    out=[]
    for S in subs:
        M=flat(T,S); rho=M@M.conj().T
        out.append((float(np.linalg.norm(rho-I)**2),S))
    out.sort(reverse=True); return out

def apply_Zpow(T,p,k):
    shape=[1]*8; shape[p]=4
    return T*np.array([lam[j]**k for j in range(4)]).reshape(shape)

def make_state(A,s,sp,pvals):
    out=np.zeros_like(A); Wk=A.copy()
    for k in range(4):
        coef=sum(pvals[r]*(roots[r]**(-k)) for r in range(4))/4.0
        out+=coef*Wk
        Wk=apply_Zpow(apply_Zpow(Wk,s,1),sp,1)
    return out

def precompute(A,s,sp,sep):
    Grams=[]
    for T in sep:
        As=class_matrices(flat(A,T),T,s,sp)
        G=np.zeros((4,4,dim,dim),dtype=complex)
        for r in range(4):
            for q in range(4):
                G[r,q]=As[r]@As[q].conj().T
        Grams.append((T,G))
    return Grams

def loss_from_grams(Grams,pv):
    L=0.0
    for T,G in Grams:
        X=sum(np.conj(pv[q])*pv[r]*G[r,q] for r in range(4) for q in range(4))
        L+=np.linalg.norm(X-I)**2
    return L

if __name__=='__main__':
    A=np.load(r'D:/lefttosolve/oma-research/sparse1024.npy').reshape((4,)*8)
    A=A/np.linalg.norm(A)
    d0=devs(A); fail=d0[0][1]
    print('failing cut',fail,'loss',d0[0][0]*256,'/256',flush=True)
    # correctness check of class matrices for one pair/cut
    s0=fail[0]; sp0=[p for p in range(8) if p not in fail][0]
    T0=[T for T in subs if (s0 in T)!=(sp0 in T)][0]
    pv=[1,1j,-1,1]
    Psi=make_state(A,s0,sp0,pv)
    X=sum(pv[r]*class_matrices(flat(A,T0),T0,s0,sp0)[r] for r in range(4))
    print('class-matrix check',T0,np.linalg.norm(X-flat(Psi,T0)),flush=True)
    results=[]
    for s in fail:
        for sp in [p for p in range(8) if p not in fail]:
            sep=[T for T in subs if (s in T)!=(sp in T)]
            Grams=precompute(A,s,sp,sep)
            def obj(phi):
                return loss_from_grams(Grams,[np.exp(1j*phi[0]),np.exp(1j*phi[1]),np.exp(1j*phi[2]),1.0+0j])
            best=(1e18,None)
            for q in product(range(4),repeat=3):
                ph=list(np.array(q)*np.pi/2); L=obj(ph)
                if L<best[0]: best=(L,ph)
            rng=np.random.default_rng(0)
            for _ in range(20):
                x0=np.array(best[1])+0.5*rng.standard_normal(3)
                r=minimize(obj,x0,method='Nelder-Mead',options={'maxiter':4000,'xatol':1e-14,'fatol':1e-20})
                if r.fun<best[0]: best=(r.fun,list(r.x))
            pv=[np.exp(1j*best[1][0]),np.exp(1j*best[1][1]),np.exp(1j*best[1][2]),1.0]
            Psi=make_state(A,s,sp,pv)
            nrm=np.linalg.norm(Psi); Psi=Psi/nrm
            dd=devs(Psi); tot=sum(v for v,S in dd)
            results.append((tot,best[0],s,sp,best[1],dd,nrm))
            print(f'pair ({s},{sp}): sep={len(sep)} phase-loss={best[0]:.3e} '
                  f'total={tot*256:.5f}/256 good={sum(1 for v,S in dd if v<1e-18)} '
                  f'worst={dd[0][1]}:{dd[0][0]*256:.4f}/256',flush=True)
    results.sort(key=lambda r:r[0])
    best=results[0]
    print('\nBEST pair:',best[2],best[3],'total',best[0]*256,'/256')
    print('phases',best[4],'phase-loss',best[1],'norm',best[6])
    print('cuts:',[(S,round(v*256,6)) for v,S in best[5][:8]])
