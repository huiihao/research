import numpy as np
rng=np.random.default_rng(0)
def gadd(a,b): return a^b
mul=[[0]*4 for _ in range(4)]
log={1:0,2:1,3:2}; pw={0:1,1:2,2:3}
for a in range(4):
    for b in range(4):
        mul[a][b]=0 if (a==0 or b==0) else pw[(log[a]+log[b])%3]
psi=np.zeros((4,)*4,dtype=complex)
for x in range(4):
    for y in range(4):
        psi[x,y,gadd(x,y),gadd(x,mul[2][y])]=0.25
slots=[(v,l) for v in range(6) for l in range(4)]
letters=[chr(ord('a')+i) for i in range(16)]
perm=rng.permutation(24); phys=list(perm[:8]); rest=list(perm[8:])
labels={}
for k,slot in enumerate(phys): labels[slots[slot]]=letters[k]
for b in range(8):
    a1,a2=rest[2*b],rest[2*b+1]
    labels[slots[a1]]=letters[8+b]; labels[slots[a2]]=letters[8+b]
subs=[''.join(labels[(v,l)] for l in range(4)) for v in range(6)]
out=''.join(letters[k] for k in range(8))
print('subs',subs,'out',out)
eq=','.join(subs)+'->'+out
print('eq',eq)
try:
    st=np.einsum(eq,*([psi]*6),optimize='greedy')
    print('norm',np.linalg.norm(st))
except Exception as e:
    print('ERROR',repr(e))
# check repeated labels count
from collections import Counter
cnt=Counter(''.join(subs)); print('label counts',cnt)
