"""Full Weyl transform and KL (Eq. 69) validation on the correct AME(4,4).

Vectorised per-site contraction: R = psi^* (x) psi with legs i0..i3,j0..j3;
at site s contract (i_s,j_s) with the local 16x16 Weyl matrix M[(a,b),(i,j)].
Checks: chi_0=1, sum|chi|^2 = D^n = 256, then the Krawtchouk KL relations.
"""
import numpy as np, itertools
from math import comb

X4=np.array([[1 if (a+1)%4==b else 0 for b in range(4)] for a in range(4)],dtype=complex)
Z4=np.diag([1,1j,-1,-1j]).astype(complex)
labels=[(a,b) for a in range(4) for b in range(4)]
Pm={(a,b):np.linalg.matrix_power(X4,a)@np.linalg.matrix_power(Z4,b) for a,b in labels}
mul2=[0,2,3,1]
psi=np.zeros((4,)*4,dtype=complex)
for x in range(4):
    for y in range(4):
        psi[x,y,x^y,x^mul2[y]]=0.25

M=np.zeros((16,16),dtype=complex)
for c,(a,b) in enumerate(labels):
    for i in range(4):
        for j in range(4):
            M[c,i*4+j]=Pm[(a,b)][i,j]

R=np.outer(psi.reshape(-1).conj(), psi.reshape(-1)).reshape(1,4**4,4**4)
for s in range(4):
    a_=R.reshape(16**s, 4, 4**(3-s), 4, 4**(3-s))
    a_=a_.transpose(0,1,3,2,4).reshape(16**s,16,4**(3-s)*4**(3-s))
    a_=np.tensordot(M,a_,axes=([1],[1]))   # (16,16^s,rest)
    a_=np.moveaxis(a_,0,1)                 # (16^s,16,rest)
    R=a_.reshape(16**(s+1),4**(3-s),4**(3-s))
chi=R.reshape((16,)*4)
print('chi_0 =',chi[0,0,0,0])
print('sum |chi|^2 =',np.sum(np.abs(chi)**2),' expected 256')

# direct spot check on a few letters
rng=np.random.default_rng(0)
maxerr=0.0
for _ in range(10):
    A=[int(rng.integers(4)) for _ in range(4)]
    B=[int(rng.integers(4)) for _ in range(4)]
    E=np.array([[1.0+0j]])
    for s in range(4):
        E=np.kron(E,Pm[(A[s],B[s])])
    v=np.vdot(psi.reshape(-1),E@psi.reshape(-1))
    got=chi[A[0]*4+B[0],A[1]*4+B[1],A[2]*4+B[2],A[3]*4+B[3]]
    maxerr=max(maxerr,abs(v-got))
print('direct spot-check max error:',maxerr)

# weight enumerator
A5=np.zeros(5); tot=0.0
for a in itertools.product(range(4),repeat=4):
    for b in itertools.product(range(4),repeat=4):
        w=sum(1 for s in range(4) if (a[s],b[s])!=(0,0))
        A5[w]+=abs(chi[a[0]*4+b[0],a[1]*4+b[1],a[2]*4+b[2],a[3]*4+b[3]])**2
print('A_i:',np.round(A5,10),' sum:',A5.sum())
def kraw(j,i,n,q):
    return sum(((-1)**al)*(q-1)**(j-al)*comb(i,al)*comb(n-i,j-al) for al in range(j+1))
D=4; n=4; Q=16
for j in range(n+1):
    lhs=sum(kraw(j,i,n,Q)*A5[i] for i in range(n+1))/D**n
    rhs=A5[j]
    rel='EQUAL' if abs(lhs-rhs)<1e-9 else ('>=' if lhs>=rhs-1e-9 else 'VIOLATED')
    print(f'j={j}: lhs={lhs:.10f} rhs={rhs:.10f} {rel}')
