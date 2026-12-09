"""Full 35-cut tables for pair (s,s')=(0,1) of the 4-branch Z-orbit.

(A) minimise total 35-cut loss over c in C^4
(B) minimise the failing-cut deviation alone over c in C^4
Report precise values, ranks, all cuts; save states and coefficients.
"""
import numpy as np
from itertools import combinations, product
from scipy.optimize import minimize

subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
I256=np.eye(256)/256
A=np.load(r'D:/lefttosolve/oma-research/sparse1024.npy').reshape((4,)*8); A=A/np.linalg.norm(A)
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
    P=sum(c[k]*br[k] for k in range(4)); return P/np.linalg.norm(P)
def param_to_c(x):
    c=x[:4]+1j*x[4:]; n=np.linalg.norm(c); return c/n if n>1e-14 else c
def build_form(br):
    L=np.zeros((16,16),dtype=complex); h=np.zeros(16,dtype=complex)
    for S in subs:
        Ms=[flat(b,S) for b in br]; vs=[]
        for k in range(4):
            for l in range(4):
                G=Ms[k]@Ms[l].conj().T; vs.append(G.reshape(-1)); h[k*4+l]+=np.trace(G)
        V=np.array(vs); L+=V.conj()@V.T
    return L,h
def loss_from_c(c,L,h,const):
    cvec=np.array([c[k]*np.conj(c[l]) for k in range(4) for l in range(4)])
    return float(np.real(np.conj(cvec)@L@cvec) - (2/256)*np.real(np.dot(cvec,h)) + const)
def optimise(obj,x0s,niter=2000):
    best=(1e18,None); rng=np.random.default_rng(0)
    for i,x0 in enumerate(x0s):
        r=minimize(obj,x0,method='Nelder-Mead',options={'maxiter':niter,'xatol':1e-14,'fatol':1e-22})
        if r.fun<best[0]: best=(r.fun,r.x)
    return best
def table(name,T,fail):
    d=devs(T); T_=sum(d.values())
    print(f'--- {name}: total {T_*256:.9f}/256  max {max(d.values())*256:.6f}/256 '
          f'good<1e-10 {sum(1 for v in d.values() if v<1e-10)}/35')
    for S in subs:
        x=d[S]*256
        if x>1e-6 or S==fail:
            print(f'    {S}: {x:.9f}/256   (dev {d[S]:.3e})')
    M=flat(T,fail); sv=np.linalg.svd(M,compute_uv=False)
    print(f'    failing-cut rank={int((sv>1e-9*sv.max()).sum())}, sv[0]={sv[0]:.10f}, sv[63]={sv[63]:.3e}, sv[64]={sv[64]:.3e}')
    return d

if __name__=='__main__':
    d0=devs(A); fail=max(d0,key=d0.get)
    s,sp=0,1
    print('seed fail',fail,'seed total',sum(d0.values())*256,'/256')
    br=branches(s,sp); L,h=build_form(br)
    grid=[]
    for q in product(range(4),repeat=4):
        pv=np.array([lam[j]**q[j] for j in range(4)])
        c=np.array([sum(pv[r]*(lam[r]**(-k)) for r in range(4))/4.0 for k in range(4)])
        grid.append(np.concatenate([c.real,c.imag]))
    rng=np.random.default_rng(1)
    x0s=[grid[0]]+[np.concatenate([rng.standard_normal(4),rng.standard_normal(4)]) for _ in range(100)]
    def objA(x): return loss_from_c(param_to_c(x),L,h,35/256)
    bA=optimise(objA,x0s)
    cA=param_to_c(bA[1]); PA=superpose(br,cA)
    print('\n(A) total-loss optimum: form',bA[0]*256,'/256; c =',cA)
    table('A best total',PA,fail)
    np.save(r'D:/lefttosolve/agents/nonstab_pueb/best4_total_state.npy',PA)
    np.save(r'D:/lefttosolve/agents/nonstab_pueb/best4_total_coeffs.npy',cA)

    def objB(x):
        c=param_to_c(x); M=sum(c[k]*flat(br[k],fail) for k in range(4))
        rho=M@M.conj().T; return float(np.linalg.norm(rho-I256)**2)
    x0s=[np.concatenate([rng.standard_normal(4),rng.standard_normal(4)]) for _ in range(120)]
    # include a few structured starts
    for j in range(4):
        c=np.zeros(4,dtype=complex); c[j]=1; x0s.append(np.concatenate([c.real,c.imag]))
    bB=optimise(objB,x0s,niter=1500)
    cB=param_to_c(bB[1]); PB=superpose(br,cB)
    print('\n(B) failing-cut optimum: form',bB[0], '(',bB[0]*256, '/256 ); c =',cB)
    table('B best failing cut',PB,fail)
    np.save(r'D:/lefttosolve/agents/nonstab_pueb/best4_fail_state.npy',PB)
    np.save(r'D:/lefttosolve/agents/nonstab_pueb/best4_fail_coeffs.npy',cB)
