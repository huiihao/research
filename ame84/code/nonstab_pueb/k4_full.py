"""FULL 35-cut data for the best k=4 Z-orbit superpositions.

Branches b_k = (Z_s Z_s')^k |A>, k=0..3, Z = diag(1,i,-1,-1i), |A> = exact sparse seed.
Two optimisations over c in C^4 (normalised):
  (A) total 35-cut loss   (B) failing-cut deviation alone.
For each: best over all 16 pairs (s in failing cut, s' outside), 400 random starts
plus the 64 4th-root phase grid.  Saves state and coefficients, prints all 35 cuts.
Also: full 35-cut table of the random k=4 vector with the smallest failing-cut
deviation found in the earlier 200-sample scan.
"""
import numpy as np
from itertools import combinations, product
from scipy.optimize import minimize
import time, json

subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
I256=np.eye(256)/256
A=np.load(r'D:/lefttosolve/oma-research/sparse1024.npy').reshape((4,)*8)
A=A/np.linalg.norm(A)
Z=np.diag([1,1j,-1,-1j]).astype(complex); lam=np.array([1,1j,-1,-1j])

def flat(T,S):
    comp=[k for k in range(8) if k not in S]
    return T.transpose(list(S)+comp).reshape(256,256)

def apply_Z(T,p,k):
    shape=[1]*8; shape[p]=4
    return T*np.array([lam[j]**k for j in range(4)]).reshape(shape)

def branches(s,sp):
    out=[A.copy()]; cur=A.copy()
    for k in range(1,4):
        cur=apply_Z(apply_Z(cur,s,1),sp,1); out.append(cur.copy())
    return out

def devs(T):
    out={}
    for S in subs:
        M=flat(T,S); rho=M@M.conj().T
        out[S]=float(np.linalg.norm(rho-I256)**2)
    return out

def superpose(br,c):
    P=sum(c[k]*br[k] for k in range(4))
    return P/np.linalg.norm(P)

def build_form(br):
    """L_ab = sum_T Tr(G_a^dag G_b), h_a = sum_T Tr G_a, G_(k,l)=M_k M_l^dag."""
    L=np.zeros((16,16),dtype=complex); h=np.zeros(16,dtype=complex)
    for S in subs:
        Ms=[flat(b,S) for b in br]
        vs=[]
        for k in range(4):
            for l in range(4):
                G=Ms[k]@Ms[l].conj().T
                vs.append(G.reshape(-1)); h[k*4+l]+=np.trace(G)
        V=np.array(vs); L+=V.conj()@V.T
    return L,h

def loss_from_c(c,L,h,const):
    cvec=np.array([c[k]*np.conj(c[l]) for k in range(4) for l in range(4)])
    return float(np.real(np.conj(cvec)@L@cvec) - (2/256)*np.real(np.dot(cvec,h)) + const)

def param_to_c(x):
    c=x[:4]+1j*x[4:]
    n=np.linalg.norm(c)
    return c/n if n>1e-14 else c

def optimise(obj,x0s,niter=1200):
    best=(1e18,None)
    for x0 in x0s:
        r=minimize(obj,x0,method='Nelder-Mead',options={'maxiter':niter,'xatol':1e-13,'fatol':1e-20})
        if r.fun<best[0]: best=(r.fun,r.x)
    return best

if __name__=='__main__':
    d0=devs(A); fail=max(d0,key=d0.get)
    print('seed failing cut',fail,'loss',d0[fail]*256,'/256',flush=True)
    rng=np.random.default_rng(0)
    # 64 4th-root phase grid -> coefficient vectors (inverse DFT of p)
    grid=[]
    for q in product(range(4),repeat=4):
        pv=np.array([lam[j]**q[j] for j in range(4)])
        c=np.array([sum(pv[r]*(lam[r]**(-k)) for r in range(4))/4.0 for k in range(4)])
        grid.append(np.concatenate([c.real,c.imag]))

    resultsA=[]; resultsB=[]
    for s in fail:
        for sp in [p for p in range(8) if p not in fail]:
            br=branches(s,sp); L,h=build_form(br)
            # (A) total loss
            def objA(x): return loss_from_c(param_to_c(x),L,h,35/256)
            x0s=[np.concatenate([rng.standard_normal(4),rng.standard_normal(4)]) for _ in range(100)]
            x0s=[grid[0]]+x0s
            bA=optimise(objA,x0s)
            cA=param_to_c(bA[1]); PsiA=superpose(br,cA); dA=devs(PsiA)
            totA=sum(dA.values()); maxA=max(dA.values())
            nzA=[(S,v) for S,v in dA.items() if v>1e-18]
            resultsA.append((totA,maxA,s,sp,cA,dA))
            # (B) failing-cut loss alone
            def objB(x):
                c=param_to_c(x)
                M=sum(c[k]*flat(br[k],fail) for k in range(4))
                rho=M@M.conj().T
                return float(np.linalg.norm(rho-I256)**2)
            x0s=[np.concatenate([rng.standard_normal(4),rng.standard_normal(4)]) for _ in range(100)]
            bB=optimise(objB,x0s)
            cB=param_to_c(bB[1]); PsiB=superpose(br,cB); dB=devs(PsiB)
            totB=sum(dB.values()); maxB=max(dB.values())
            if bB[0]<1e-3:
                pass
            resultsB.append((bB[0],totB,maxB,s,sp,cB,dB))
            print(f'pair ({s},{sp}): A total {totA*256:.5f}/256 max {maxA*256:.4f} '
                  f'| B fail {bB[0]*256:.5f}/256, B total {totB*256:.4f}/256, '
                  f'B good<1e-10 {sum(1 for v in dB.values() if v<1e-10)}/35',flush=True)
    resultsA.sort(key=lambda r:r[0]); resultsB.sort(key=lambda r:r[0])
    bA=resultsA[0]; bB=resultsB[0]
    print('\n=== BEST TOTAL (A) ===')
    print('pair',bA[2],bA[3],'total',bA[0]*256,'/256 max',bA[1]*256,'/256 good<1e-10',sum(1 for v in bA[5].values() if v<1e-10))
    print('coefficients c =',bA[4])
    print('all 35 cuts (x256):')
    for S in subs: print('  ',S,round(bA[5][S]*256,6))
    np.save(r'D:/lefttosolve/agents/nonstab_pueb/best4_total_state.npy',superpose(branches(bA[2],bA[3]),bA[4]))
    np.save(r'D:/lefttosolve/agents/nonstab_pueb/best4_total_coeffs.npy',bA[4])
    print('\n=== BEST FAILING CUT (B) ===')
    print('pair',bB[3],bB[4],'failing',bB[0]*256,'/256 total',bB[1]*256,'/256 max',bB[2]*256,'/256 good<1e-10',sum(1 for v in bB[6].values() if v<1e-10))
    print('coefficients c =',bB[5])
    print('all 35 cuts (x256):')
    for S in subs: print('  ',S,round(bB[6][S]*256,6))
    np.save(r'D:/lefttosolve/agents/nonstab_pueb/best4_fail_state.npy',superpose(branches(bB[3],bB[4]),bB[5]))
    np.save(r'D:/lefttosolve/agents/nonstab_pueb/best4_fail_coeffs.npy',bB[5])
    # random scan: best failing-cut vector among 200 random c, pair (0,1)
    s,sp=fail[0],1; br=branches(s,sp); rng=np.random.default_rng(7)
    best=(1e9,None)
    for _ in range(200):
        c=rng.standard_normal(4)+1j*rng.standard_normal(4); c/=np.linalg.norm(c)
        M=sum(c[k]*flat(br[k],fail) for k in range(4)); rho=M@M.conj().T
        v=float(np.linalg.norm(rho-I256)**2)
        if v<best[0]: best=(v,c.copy())
    Psi=superpose(br,best[1]); d=devs(Psi)
    print('\n=== random 200-sample best failing-cut vector, pair (0,1) ===')
    print('failing',best[0]*256,'/256 total',sum(d.values())*256,'/256 good<1e-10',sum(1 for v in d.values() if v<1e-10))
    print('coefficients c =',best[1])
    np.save(r'D:/lefttosolve/agents/nonstab_pueb/rand4_fail_state.npy',Psi)
    np.save(r'D:/lefttosolve/agents/nonstab_pueb/rand4_fail_coeffs.npy',best[1])
