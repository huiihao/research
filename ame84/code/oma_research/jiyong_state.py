import numpy as np, itertools
from itertools import combinations
mul=[[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]]
G=[
 [0,0,1,0,1,2,2,1],
 [0,0,2,2,1,1,1,0],
 [1,2,0,3,2,0,1,3],
 [0,2,3,0,1,0,3,1],
 [1,1,2,1,0,1,0,2],
 [2,1,0,0,1,0,3,1],
 [2,1,1,3,0,3,0,0],
 [1,0,3,1,2,1,0,0],
]
def trace4(x): return 1 if x in (2,3) else 0
X=np.array(list(itertools.product(range(4),repeat=8)),dtype=np.int64)
psi=np.zeros(X.shape[0],dtype=complex)
for idx,x in enumerate(X):
    q=0
    for i in range(8):
        for j in range(i+1,8):
            q ^= mul[G[i][j]][mul[x[i]][x[j]]]
    psi[idx]=(-1.0)**trace4(q)/256.0
print('norm',np.linalg.norm(psi))
subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
rows=[]
for S in subs:
    comp=[i for i in range(8) if i not in S]
    T2=psi.reshape((4,)*8).transpose(list(S)+comp).reshape(256,-1)
    rho=T2@T2.conj().T
    dev=float(np.linalg.norm(rho-np.eye(256)/256)**2)
    sv=np.linalg.svd(T2,compute_uv=False)
    rows.append((dev,S,int((sv>1e-8).sum()),sv.max()))
rows.sort(reverse=True)
for dev,S,rank,mx in rows[:6]:
    print(f'{dev:.9f} {S} rank {rank} maxsv {mx:.6f}')
print('good cuts (dev<1e-10):',sum(1 for d,_,_,_ in rows if d<1e-10),'of',len(rows))
# separation counts for crossing pairs
fail=(0,3,5,6)
good=[S for S in subs if tuple(sorted(S))!=fail and tuple(sorted(set(range(8))-set(S)))!=fail]
cross=[(i,j) for i in fail for j in (set(range(8))-set(fail))]
for (i,j) in cross:
    sep=sum(1 for S in good if ((i in S)!=(j in S)))
    print('pair',(i,j),'good cuts separated',sep)
