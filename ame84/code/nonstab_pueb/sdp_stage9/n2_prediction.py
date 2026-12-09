"""n=2 predicted block spectrum for the Sp(2,Z4) wr S2 commutant, from
A = Sym^2(A_1), A_1 = M_3 + M_2 + C^3.  Ground truth for the n=2 brute-force
validation of the embedding."""
from math import comb
from collections import Counter

def partitions(n, maxpart=None):
    if maxpart is None: maxpart = n
    if n == 0:
        yield ()
        return
    for f in range(min(n, maxpart), 0, -1):
        for rest in partitions(n - f, f):
            yield (f,) + rest

def gl_dim(lam,d):
    lam=list(lam)+[0]*(d-len(lam)); num=1; den=1
    for i in range(d):
        for j in range(i+1,d):
            num*=lam[i]-lam[j]+j-i; den*=j-i
    return num//den

for n in (2,3,4):
    blocks=Counter()
    for a in range(n+1):
        for b in range(n+1-a):
            c=n-a-b
            ncol=comb(c+2,2)
            for lam in partitions(a):
                if len(lam)>3: continue
                d3=gl_dim(lam,3)
                for mu in partitions(b):
                    if len(mu)>2: continue
                    d2=gl_dim(mu,2)
                    blocks[d3*d2]+=ncol
    print(f'n={n} predicted blocks (size: count):')
    for s in sorted(blocks): print('   ',s,':',blocks[s])
    print('   total blocks:',sum(blocks.values()),
          ' sum of squares:',sum(s*s*c for s,c in blocks.items()))
