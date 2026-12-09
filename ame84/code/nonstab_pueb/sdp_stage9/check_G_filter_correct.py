"""On the correct AME(4,4) state, show that the stage-1 pure-zero filter
(require wt(a), wt(b), wt(a-b) in {0} u [delta,n)) is valid for Gamma but
NOT for the state Gram matrix G_{ab}=<E_a^dag E_b>: choose wt(a)=1,
wt(a-b)=3, so G = phase * <E_{b-a}> with weight 3 >= delta, generally nonzero,
while the filter would discard it because wt(a)=1.
"""
import numpy as np

X4=np.array([[1 if (a+1)%4==b else 0 for b in range(4)] for a in range(4)],dtype=complex)
Z4=np.diag([1,1j,-1,-1j]).astype(complex)
labels=[(a,b) for a in range(4) for b in range(4)]
Pm={(a,b):np.linalg.matrix_power(X4,a)@np.linalg.matrix_power(Z4,b) for a,b in labels}
mul_alpha=[0,2,3,1]
# correct AME(4,4): |x, y, x+y, x + alpha*y> (addition is xor in this labeling)
psi=np.zeros(256,dtype=complex)
for x in range(4):
    for y in range(4):
        psi[((x*4+y)*4+(x^y))*4+(x^mul_alpha[y])]=0.25

def Eop(A):
    M=np.array([[1.0+0j]])
    for s in range(4): M=np.kron(M,Pm[(A[2*s],A[2*s+1])])
    return M
def wt(A): return sum(1 for s in range(4) if (A[2*s],A[2*s+1])!=(0,0))
def sub(A,B): return tuple((A[i]-B[i])%4 for i in range(8))
def add(A,B): return tuple((A[i]+B[i])%4 for i in range(8))

rng=np.random.default_rng(2)
found=0; maxv=0.0; ex=None
for _ in range(4000):
    a=tuple(int(rng.integers(4)) for _ in range(8))
    c=tuple(int(rng.integers(4)) for _ in range(8))
    if wt(a)!=1 or not (3<=wt(c)<=4): continue
    b=add(a,c)
    wa,wb,wd=wt(a),wt(b),wt(sub(a,b))
    if not (wa==1 and wd==wt(c) and wd>=3): continue
    G=np.vdot(psi,Eop(a).conj().T@(Eop(b)@psi))
    if abs(G)>1e-8:
        found+=1; maxv=max(maxv,abs(G))
        if ex is None: ex=(wa,wb,wd,abs(G))
print('filtered pairs (wt(a)=1 but wt(a-b)>=3) with nonzero G:',found,'max|G|',maxv)
print('example (wa,wb,wab,|G|):',ex)
