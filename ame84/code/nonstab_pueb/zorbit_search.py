"""Exact 3-parameter search for a 4-branch Z-orbit AME(8,4) state.

Fix the exact 34/35 GF(2)-linear state |A> with failing cut S (rank-64 marginal).
Choose s in S, s' outside S, W = Z_s Z_s' with Z = diag(1,i,-1,-i).
Consider |Psi(p)> = p(W)|A> where p has values p_r in {1,i,-1,-i} on the
eigenvalues r of W (|p_r| constant => p(W) unitary => every cut not separating
s,s' stays max mixed).

At a separating cut T the flattening is
   X_T(p) = sum_{r in {1,i,-1,-i}} p_r A_r(T),
   A_r(T) = sum_{lambda_j lambda_m = r} P_j M_T Q_m
with P_j,Q_m the spectral projectors of Z on the two parties.
The state is normalised (rho=1) and AME at T iff X_T(p) X_T(p)^dag = I/256.

Search over the 3 relative phases (grid + local optimisation), all 16 pairs.
"""
import numpy as np
from itertools import combinations, product
from scipy.optimize import minimize

subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
dim=256
I=np.eye(dim)/dim
lam=np.array([1,1j,-1,-1j])
roots=[1,1j,-1,-1j]
def root_index(x):
    for k,l in enumerate(lam):
        if abs(x-l)<1e-9: return k
    raise ValueError(x)

def flat(T,S):
    comp=[k for k in range(8) if k not in S]
    return T.transpose(list(S)+comp).reshape(dim,dim)

def embed(op,pos,n=4):
    mats=[np.eye(4)]*n
    mats[pos]=op
    out=np.array([[1.0]])
    for X in mats: out=np.kron(out,X)
    return out

proj=[np.diag((np.arange(4)==j).astype(float)) for j in range(4)]

def class_matrices(M,T,s,sp):
    """A_r = sum_{j,m: lam_j lam_m = r} (E_j on row party) M (E_m on col party).

    The two parties are on opposite sides; the row party is s if s in T else sp.
    """
    comp=[k for k in range(8) if k not in T]
    assert (s in T) != (sp in T), 'cut does not separate the two parties'
    rowp, colp = (s, sp) if s in T else (sp, s)
    rpos=list(T).index(rowp); cpos=comp.index(colp)
    Erow=[embed(proj[j],rpos) for j in range(4)]
    Ecol=[embed(proj[m],cpos) for m in range(4)]
    A=[np.zeros((dim,dim),dtype=complex) for _ in range(4)]
    for j in range(4):
        for m in range(4):
            A[root_index(lam[j]*lam[m])]+= Erow[j]@M@Ecol[m]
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
    """|Psi> = p(W)|A>, p(x)=sum c_k x^k, c_k=(1/4)sum_r p_r r^{-k}."""
    out=np.zeros_like(A); Wk=A.copy()
    for k in range(4):
        coef=sum(pvals[r]*(roots[r]**(-k)) for r in range(4))/4.0
        out+=coef*Wk
        Wk=apply_Zpow(apply_Zpow(Wk,s,1),sp,1)
    return out

if __name__=='__main__':
    A=np.load(r'D:/lefttosolve/oma-research/sparse1024.npy').reshape((4,)*8)
    A=A/np.linalg.norm(A)
    d0=devs(A); fail=d0[0][1]
    print('failing cut',fail,'loss',d0[0][0]*256,'/256')
    # sanity: class matrices reproduce the flattening of p(W)|A>
    s,sp=fail[0],[p for p in range(8) if p not in fail][0]
    pv=[1,1j,-1,1]
    Psi=make_state(A,s,sp,pv)
    T=[T for T in subs if (s in T)!=(sp in T)][0]
    X=sum(pv[r]*class_matrices(flat(A,T),T,s,sp)[r] for r in range(4))
    print('class-matrix check on',T,':',np.linalg.norm(X-flat(Psi,T)))

    results=[]
    for s in fail:
        for sp in [p for p in range(8) if p not in fail]:
            sep=[T for T in subs if (s in T)!=(sp in T)]
            Ablocks=[(T,class_matrices(flat(A,T),T,s,sp)) for T in sep]
            def loss_phases(phi):
                pv=[np.exp(1j*phi[0]),np.exp(1j*phi[1]),np.exp(1j*phi[2]),1.0]
                L=0.0
                for T,As in Ablocks:
                    X=sum(pv[r]*As[r] for r in range(4))
                    R=X@X.conj().T
                    L+=np.linalg.norm(R-I)**2
                return L
            best=(1e18,None)
            for q in product(range(4),repeat=3):
                ph=list(np.array(q)*np.pi/2)
                L=loss_phases(ph)
                if L<best[0]: best=(L,ph)
            for _ in range(6):
                x0=np.array(best[1])+0.3*np.random.randn(3)
                r=minimize(loss_phases,x0,method='Nelder-Mead',
                           options={'maxiter':3000,'xatol':1e-13,'fatol':1e-18})
                if r.fun<best[0]: best=(r.fun,list(r.x))
            pv=[np.exp(1j*best[1][0]),np.exp(1j*best[1][1]),np.exp(1j*best[1][2]),1.0]
            Psi=make_state(A,s,sp,pv); Psi=Psi/np.linalg.norm(Psi)
            dd=devs(Psi); tot=sum(v for v,S in dd)
            results.append((tot,best[0],s,sp,best[1],dd))
            print(f'pair ({s},{sp}): sep={len(sep)} phase-loss={best[0]:.3e} '
                  f'total={tot*256:.4f}/256 good={sum(1 for v,S in dd if v<1e-18)} '
                  f'worst={dd[0][1]}:{dd[0][0]*256:.4f}/256')
    results.sort(key=lambda r:r[0])
    print('\nBEST pair:',results[0][2],results[0][3],'total',results[0][0]*256,'/256')
    print('phases',results[0][4],'phase-loss',results[0][1])
    print('cuts:',[(S,round(v*256,6)) for v,S in results[0][5][:8]])
