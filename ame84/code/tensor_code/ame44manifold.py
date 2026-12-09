import numpy as np
from itertools import combinations

def gadd(a,b): return a^b
MUL=[[0]*4 for _ in range(4)]; LOG={1:0,2:1,3:2}; PW={0:1,1:2,2:3}
for a in range(4):
    for b in range(4):
        MUL[a][b]=0 if (a==0 or b==0) else PW[(LOG[a]+LOG[b])%3]

def ame44_mds():
    psi=np.zeros((4,)*4,dtype=complex)
    for x in range(4):
        for y in range(4):
            psi[x,y,gadd(x,y),gadd(x,MUL[2][y])]=0.25
    return psi.reshape(-1)

PAIRS=[(0,1),(0,2),(0,3)]
def flat(v,p):
    T=v.reshape((4,)*4); cc=[k for k in range(4) if k not in p]
    return np.transpose(T,list(p)+cc).reshape(16,16)

IU16=np.eye(16)/16
def constraints(v):
    out=np.empty(768)
    j=0
    for p in PAIRS:
        M=flat(v,p); rho=M@M.conj().T-IU16
        # upper triangle real + strictly upper imag
        a,b=np.triu_indices(16)
        out[j:j+len(a)]=rho[a,b].real
        j+=len(a)
        ru=rho[np.triu_indices(16,1)]
        out[j:j+len(ru)]=ru.imag
        j+=len(ru)
    return out

def jacobian(v,E=1e-5):
    N=len(v); cols=np.empty((768,2*N))
    for k in range(N):
        vp=v.copy(); vp[k]+=E; vm=v.copy(); vm[k]-=E
        cols[:,2*k]=(constraints(vp)-constraints(vm))/(2*E)
        vp=v.copy(); vp[k]+=1j*E; vm=v.copy(); vm[k]-=1j*E
        cols[:,2*k+1]=(constraints(vp)-constraints(vm))/(2*E)
    return cols

def newton_project(v,iters=12,tol=1e-12,verbose=False):
    v=v.copy()
    for it in range(iters):
        f=constraints(v); nf=np.linalg.norm(f)
        if verbose: print('   newton it',it,'|f|',nf)
        if nf<tol: break
        J=jacobian(v)
        d,res,rank,sv=np.linalg.lstsq(J,-f,rcond=None)
        v=v+d[0::2]+1j*d[1::2]
    return v,constraints(v)

def sample_manifold(v0,eps,seed,project=True):
    rng=np.random.default_rng(seed)
    J=jacobian(v0)
    U,s,Vt=np.linalg.svd(J,full_matrices=True)
    # null space: last (512-rank) right singular vectors
    rank=int((s>1e-8*s[0]).sum())
    Nsp=Vt[rank:].T  # 512 x (512-rank)
    coef=rng.normal(size=Nsp.shape[1])
    d=Nsp@coef
    v=v0+eps*(d[0::2]+1j*d[1::2])
    v=v/np.linalg.norm(v)
    if project:
        v,f=newton_project(v)
        v=v/np.linalg.norm(v)
        return v,f
    return v,None
