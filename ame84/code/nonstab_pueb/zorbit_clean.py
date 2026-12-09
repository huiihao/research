"""Exact phase search for the 4-branch Z-orbit ansatz (clean version).

|Psi(p)> = sum_r p_r P_r(W) |A>,  W = Z_s Z_s',  p_r = p(r) on the four roots.
|p_r| = 1 => p(W) unitary => every cut not separating s,s' stays exactly max mixed.
At a separating cut T the flattening is M_T(p) = sum_r p_r A_r(T).
Objective: sum_T || M_T(p) - I/256 ||_F^2
         = conj(p)^T P p - (2/256) Re(p.t) + nsep/256,
P_{rq} = sum_T Tr(A_r^dag A_q),  t_r = sum_T Tr A_r.
Search over the 3 relative phases; all 16 pairs; full 35-cut check at the end.
"""
import numpy as np
from itertools import combinations, product
from scipy.optimize import minimize
import time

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
    P=np.zeros((4,4),dtype=complex); t=np.zeros(4,dtype=complex)
    for T in sep:
        As=class_matrices(flat(A,T),T,s,sp)
        for r in range(4):
            t[r]+=np.trace(As[r])
            for q in range(4):
                P[r,q]+=np.trace(As[r].conj().T@As[q])
    return P,t

def loss_form(pv,P,t,nsep):
    return float(np.real(np.conj(pv)@P@pv) - (2/256)*np.real(np.dot(pv,t)) + nsep/256)

if __name__=='__main__':
    t0=time.time()
    A=np.load(r'D:/lefttosolve/oma-research/sparse1024.npy').reshape((4,)*8)
    A=A/np.linalg.norm(A)
    d0=devs(A); fail=d0[0][1]
    print('failing cut',fail,'loss',d0[0][0]*256,'/256',flush=True)
    # form check on one cut
    s0,sp0=fail[0],[p for p in range(8) if p not in fail][0]
    T0=[T for T in subs if (s0 in T)!=(sp0 in T)][0]
    As=class_matrices(flat(A,T0),T0,s0,sp0)
    P0=np.array([[np.trace(As[r].conj().T@As[q]) for q in range(4)] for r in range(4)])
    t0v=np.array([np.trace(x) for x in As])
    rng=np.random.default_rng(1)
    for _ in range(3):
        pv=[np.exp(1j*x) for x in rng.uniform(0,2*np.pi,3)]+[1.0+0j]
        M=sum(pv[r]*As[r] for r in range(4))
        direct=np.linalg.norm(M-I)**2
        form=loss_form(pv,P0,t0v,1)
        print(f'form check: direct={direct:.12f} form={form:.12f} diff={abs(direct-form):.2e}')

    results=[]
    for s in fail:
        for sp in [p for p in range(8) if p not in fail]:
            sep=[T for T in subs if (s in T)!=(sp in T)]
            P,t=precompute(A,s,sp,sep); nsep=len(sep)
            def obj(phi):
                pv=np.array([np.exp(1j*phi[0]),np.exp(1j*phi[1]),np.exp(1j*phi[2]),1.0+0j])
                return loss_form(pv,P,t,nsep)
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
            Psi=make_state(A,s,sp,pv); nrm=np.linalg.norm(Psi); Psi=Psi/nrm
            dd=devs(Psi); tot=sum(v for v,S in dd)
            results.append((tot,best[0],s,sp,best[1],dd,nrm))
            print(f'pair ({s},{sp}): form-loss={best[0]:.6e} total={tot*256:.5f}/256 '
                  f'good={sum(1 for v,S in dd if v<1e-18)} worst={dd[0][1]}:{dd[0][0]*256:.4f}/256 '
                  f't={time.time()-t0:.0f}s',flush=True)
    results.sort(key=lambda r:r[0])
    b=results[0]
    print('\nBEST pair:',b[2],b[3],'total',b[0]*256,'/256')
    print('phases',b[4],'form-loss',b[1],'norm',b[6])
    print('cuts:',[(S,round(v*256,6)) for v,S in b[5][:8]])
