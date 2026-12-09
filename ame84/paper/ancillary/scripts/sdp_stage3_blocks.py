"""Stage 3: S7 Specht block decomposition and tractability of the PSD route.

Non-invariant moment space V = (C^16)^{otimes 7} (16 local pair-orbit types),
S7 permutes the 7 sites.  By Schur-Weyl,
   V = sum_lambda Specht_lambda(S7) (x) M_lambda,   dim M_lambda = s_lambda(1^16).
An S7-invariant moment matrix has PSD blocks M_lambda of size s_lambda(1^16).
The number of S7-invariant entries is sum_lambda s_lambda(1^16)^2 = number of
S7-orbits on pairs of labels = C(7+16^2-1,7) = C(262,7).
"""
from math import comb, factorial
from fractions import Fraction

def partitions(n, maxp=None):
    if maxp is None: maxp=n
    if n==0:
        yield ()
        return
    for first in range(min(n,maxp),0,-1):
        for rest in partitions(n-first, first):
            yield (first,)+rest

def hooks(lam):
    """hook length for each cell (i,j); lam is a partition tuple"""
    conj=[sum(1 for r in lam if r>j) for j in range(lam[0])]
    out=[]
    for i,row in enumerate(lam):
        for j in range(row):
            out.append((i,j, row-j + conj[j]-i -1))
    return out

def schur_at_one(lam, d):
    """s_lam(1^d) via hook-content formula"""
    val=Fraction(1)
    for (i,j,h) in hooks(lam):
        val*=Fraction(d + j - i, h)
    assert val.denominator==1, (lam,val)
    return int(val)

n=7; d=16
print('partitions of',n,':')
tot_sq=0; tot_dim=0; rows=[]
for lam in partitions(n):
    m=schur_at_one(lam,d)
    dim_specht=factorial(n)
    # Specht dimension via hook formula
    dim=factorial(n)
    for (i,j,h) in hooks(lam): dim//=h
    tot_sq+=m*m; tot_dim+=m*dim
    rows.append((lam,m,dim))
    print(f'  lambda={lam}: m_lambda=s_lam(1^{d})={m:,}  dim Specht={dim}')
print('sum m_lambda^2 =',f'{tot_sq:,}')
print('C(262,7) =',f'{comb(262,7):,}')
print('sum m_lambda*dim =',f'{tot_dim:,}',' vs 16^7 =',f'{16**7:,}')
big=max(rows,key=lambda r:r[1])
print('largest S7 block:',big[0],'size',f'{big[1]:,}')
triv=[r for r in rows if r[0]==(7,)][0]
print('trivial S7 block (invariant subspace):',f'{triv[1]:,}; after zeros/swap 146,419')
# memory estimates
def mem_gb(m):
    return (m*m/2*8)/1e9
for nm,m in [('trivial S7 block 170,544',170544),('trivial after zeros/swap 146,419',146419),
             ('largest S7 block '+str(big[1]),big[1])]:
    print(f'memory {nm}: dense symmetric real = {mem_gb(m):.3g} GB (matrix only)')
# Sp wr S7 bound
V=170544
print('Sp wr S7 variable count 170,544 -> largest PSD block <= floor(sqrt(170544)) =',int(V**0.5))
