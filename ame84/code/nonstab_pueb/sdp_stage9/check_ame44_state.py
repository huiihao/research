"""Check whether the 4-ququart state used as the AME(4,4) control really has
all 2-party marginals I/16.  Compare the GF(4)-multiplication construction with
the orthogonal-Latin-square construction (x, y, x+y, x+alpha*y)."""
import numpy as np
from itertools import combinations

def margins(psi):
    T=psi.reshape((4,)*4)
    out=[]
    for S in combinations(range(4),2):
        cc=[k for k in range(4) if k not in S]
        M=T.transpose(list(S)+cc).reshape(16,16)
        rho=M@M.conj().T
        out.append((S,float(np.linalg.norm(rho-np.eye(16)/16))))
    return out

# GF(4) addition is xor; primitive element alpha with alpha^2=alpha+1
# represent GF(4) as {0,1,2,3} with 1=1, 2=alpha, 3=alpha+1; alpha*x = mul_alpha[x]
mul_alpha=[0,2,3,1]   # x -> alpha*x
def addf(x,y): return x^y

# state A: (x, y, x xor y, x*_GF4 y)  -- multiplication table with zero row
mul=[[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]]
psiA=np.zeros(256,dtype=complex)
for x in range(4):
    for y in range(4):
        psiA[((x*4+y)*4+(addf(x,y)))*4+(mul[x][y])]=0.25

# state B: (x, y, x+y, x+alpha*y)  -- two linear MOLS
psiB=np.zeros(256,dtype=complex)
for x in range(4):
    for y in range(4):
        psiB[((x*4+y)*4+(addf(x,y)))*4+(addf(x,mul_alpha[y]))]=0.25

for name,psi in [('A: x*_GF4 y',psiA),('B: x+alpha y',psiB)]:
    errs=margins(psi)
    print(name)
    for S,e in errs: print('   cut',S,'deviation from I/16:',e)
