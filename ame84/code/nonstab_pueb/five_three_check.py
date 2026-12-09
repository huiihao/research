"""Verify the 5+3 split for every valid 5-set S.

For a 5-set S and the 34/35 seed: the 35 unordered 4-cuts split into
  5 inside-S cuts  (one side is a 4-subset of S; rep has |T cap S| in {4,1})
  30 mixed cuts    (|T cap S| in {2,3}; every complement pair)
Claim to verify: for every valid S (containing neither U=(0,5,6,7) nor U^c):
the 5 inside-S cuts are exactly max mixed, and among the 30 mixed cuts exactly
one (the cut U) fails, with deviation exactly 3/256.
"""
import numpy as np
from itertools import combinations

subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
I=np.eye(256)/256
A=np.load(r'D:/lefttosolve/oma-research/sparse1024.npy').reshape((4,)*8); A=A/np.linalg.norm(A)
dev={}
for S in subs:
    M=A.transpose(list(S)+[k for k in range(8) if k not in S]).reshape(256,256)
    dev[S]=float(np.linalg.norm(M@M.conj().T-I)**2)
U=(0,5,6,7); Uc=tuple(sorted(set(range(8))-set(U)))
print('failing cut U',U,'U^c',Uc,'dev',dev[U]*256,'/256')

def cut_type(S,T):
    """return 'inside' if T or T^c is a 4-subset of S, else 'mixed'."""
    Tc=tuple(sorted(set(range(8))-set(T)))
    return 'inside' if (set(T)<=set(S) or set(Tc)<=set(S)) else 'mixed'

five=list(combinations(range(8),5))
valid=[]; bad_count=[]
for S in five:
    if set(U)<=set(S) or set(Uc)<=set(S): continue
    valid.append(S)
    inside=[T for T in subs if cut_type(S,T)=='inside']
    mixed=[T for T in subs if cut_type(S,T)=='mixed']
    ins_dev=[dev[T] for T in inside]
    mix_dev=[dev[T] for T in mixed]
    bad=[(T,dev[T]*256) for T in mixed if dev[T]>1e-18]
    bad_count.append((len(inside),len(mixed),sum(1 for v in ins_dev if v<1e-18),len(bad),bad))
print('valid 5-sets:',len(valid))
from collections import Counter
c=Counter((a,b,x,y) for a,b,x,y,_ in bad_count)
print('counts (n_inside, n_mixed, n_inside_exact, n_mixed_bad):',dict(c))
allbad=Counter()
for a,b,x,y,bad in bad_count:
    for T,v in bad: allbad[T]+=1
print('the single bad mixed cut over all valid S:',dict(allbad))
# detailed example
S=valid[0]
print('\nexample valid S =',S)
print(' inside-S cuts:',[T for T in subs if cut_type(S,T)=='inside'])
for T in subs:
    if cut_type(S,T)=='inside':
        print('   inside',T,dev[T]*256,'/256')
print(' mixed cuts with nonzero deviation:',[(T,dev[T]*256) for T in subs if cut_type(S,T)=='mixed' and dev[T]>1e-18])
print(' number of mixed cuts:',sum(1 for T in subs if cut_type(S,T)=='mixed'))
