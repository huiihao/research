"""Validity of the Gamma pure-code zeros on the known AME(4,4) control.

Condition A of arXiv:2408.10323: Gamma_{AB}=0 if any of
wt(E_A), wt(E_B), wt(E_A E_B^dag) lies in (0, delta).  For AME(4,4) (n=4,
D=4, K=1, delta=3), test random pairs (A,B) with such weights, computing
Gamma_{AB}=chi_A^* chi_B <E_A E_B^dag> directly from 256x256 matrices.
"""
import numpy as np, itertools

X4=np.array([[1 if (a+1)%4==b else 0 for b in range(4)] for a in range(4)],dtype=complex)
Z4=np.diag([1,1j,-1,-1j]).astype(complex)
labels=[(a,b) for a in range(4) for b in range(4)]
Pm={(a,b):np.linalg.matrix_power(X4,a)@np.linalg.matrix_power(Z4,b) for a,b in labels}

# correct AME(4,4) state: |x, y, x+y, x+alpha*y>, alpha*y = mul[2][y] = [0,2,3,1]
mul=[[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]]
psi=np.zeros(256,dtype=complex)
for x in range(4):
    for y in range(4):
        psi[((x*4+y)*4+(x^y))*4+(x^mul[2][y])]=0.25

def Eop(A):
    M=np.array([[1.0+0j]])
    for s in range(4): M=np.kron(M,Pm[(A[2*s],A[2*s+1])])
    return M

def wt(A):
    return sum(1 for s in range(4) if (A[2*s],A[2*s+1])!=(0,0))

def sub(A,B):
    return tuple((A[i]-B[i])%4 for i in range(8))

rng=np.random.default_rng(11)
delta=3
bad=[]; maxv=0.0; cnt=0; tot=0
for _ in range(3000):
    A=tuple(int(rng.integers(4)) for _ in range(8))
    B=tuple(int(rng.integers(4)) for _ in range(8))
    wa,wb,wd=wt(A),wt(B),wt(sub(A,B))
    forbidden=(0<wa<delta) or (0<wb<delta) or (0<wd<delta)
    if not forbidden: continue
    tot+=1
    EA=Eop(A); EB=Eop(B)
    chiA=np.vdot(psi,EA@psi); chiB=np.vdot(psi,EB@psi)
    Gam=np.conj(chiA)*chiB*np.vdot(psi,EA@(EB.conj().T@psi))
    if abs(Gam)>1e-10:
        cnt+=1; maxv=max(maxv,abs(Gam))
        if len(bad)<5: bad.append((wa,wb,wd,abs(Gam)))
print('forbidden pairs tested:',tot,' nonzero Gamma:',cnt,' max |Gamma|:',maxv)
for rec in bad: print('  ',rec)
