import numpy as np
from itertools import combinations
np.set_printoptions(precision=4,suppress=True)

def gadd(a,b): return a^b
mul=[[0]*4 for _ in range(4)]; log={1:0,2:1,3:2}; pw={0:1,1:2,2:3}
for a in range(4):
    for b in range(4):
        mul[a][b]=0 if (a==0 or b==0) else pw[(log[a]+log[b])%3]
psi=np.zeros((4,)*4,dtype=complex)
for x in range(4):
    for y in range(4):
        psi[x,y,gadd(x,y),gadd(x,mul[2][y])]=0.25
psi=psi.reshape(-1)
N=64
# pairings: choose 2 legs as rows
pairs=[(0,1),(0,2),(0,3)]
def flat(v,p):
    T=v.reshape((4,)*4)
    cc=[k for k in range(4) if k not in p]
    return np.transpose(T,list(p)+cc).reshape(16,16)

# real parametrization: v = x + i y; Jacobian columns for x and y perturbations
def constraints(v):
    out=[]
    for p in pairs:
        M=flat(v,p)
        rho=M@M.conj().T-np.eye(16)/16
        # take real and imaginary parts of upper triangle incl diagonal
        for a in range(16):
            for b in range(a,16):
                out.append(rho[a,b].real)
                if a<b: out.append(rho[a,b].imag)
    return np.array(out)
base=constraints(psi)
print('max constraint at base',np.abs(base).max())
E=1e-6
cols=[]
for k in range(N):
    for comp in (1,1j):
        v=psi.copy(); v[k]+=E*comp
        cols.append((constraints(v)-base)/E)
J=np.array(cols).T  # (ncons, 128)
print('Jacobian shape',J.shape)
sv=np.linalg.svd(J,compute_uv=False)
print('singular values (largest, smallest nonzero):',sv[0],sv[sv>1e-8*sv[0]][-1] if (sv>1e-8*sv[0]).any() else None)
rank=int((sv>1e-6*sv[0]).sum())
print('numerical rank',rank,'nullity',2*N-rank)

# gauge directions: sum of anti-Hermitian A_i on each leg
# build basis of local-orbit tangent space numerically
gaug=[]
# for each leg, basis of anti-Hermitian 4x4
anti=[]
for a in range(4):
    for b in range(a+1,4):
        A=np.zeros((4,4),dtype=complex); A[a,b]=1; A[b,a]=-1; anti.append(A)  # real antisym
        B=np.zeros((4,4),dtype=complex); B[a,b]=1j; B[b,a]=1j; anti.append(B)  # i* symmetric
for a in range(4):
    A=np.zeros((4,4),dtype=complex); A[a,a]=1j; anti.append(A)
print('num anti-herm basis',len(anti))
for leg in range(4):
    for A in anti:
        T=np.tensordot(A,psi.reshape((4,)*4),axes=([1],[leg]))
        T=np.moveaxis(T,0,leg).reshape(-1)
        gaug.append(np.concatenate([T.real,T.imag]))
G=np.array(gaug).T  # 128 x ngauge
# rank of gauge
gsv=np.linalg.svd(G,compute_uv=False)
grank=int((gsv>1e-9*gsv[0]).sum())
print('gauge space dim (within real 128)',grank)
# component of gauge inside nullspace of J: compute J@G
JG=J@G
jsv=np.linalg.svd(JG,compute_uv=False)
print('J on gauge singular max',jsv[0] if len(jsv) else None,'min',jsv[-1] if len(jsv) else None)
print('gauge is in kernel to tol:', jsv[0] if len(jsv) else 0)
# dimension of nullspace modulo gauge: nullity - grank (approx, assuming gauge subset kernel)
print('moduli dim estimate', (2*N-rank)-grank)
