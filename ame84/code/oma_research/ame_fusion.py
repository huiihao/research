import numpy as np
from itertools import combinations

def gadd(a,b): return a^b
mul=[[0]*4 for _ in range(4)]
log={1:0,2:1,3:2}; pw={0:1,1:2,2:3}
for a in range(4):
    for b in range(4):
        mul[a][b]=0 if (a==0 or b==0) else pw[(log[a]+log[b])%3]

def ame44():
    psi=np.zeros((4,)*4,dtype=complex)
    for x in range(4):
        for y in range(4):
            psi[x,y,gadd(x,y),gadd(x,mul[2][y])]=0.25
    return psi

def reduce_dev(psi,n,d,k):
    T=psi.reshape((d,)*n); total=0.0; worst=(0.0,None)
    for S in combinations(range(n),k):
        comp=[i for i in range(n) if i not in S]
        T2=np.transpose(T,list(S)+comp); A=T2.reshape(d**k,-1)
        rho=A@A.conj().T
        dev=float(np.linalg.norm(rho-np.eye(d**k)/d**k)**2)
        total+=dev
        if dev>worst[0]: worst=(dev,S)
    return total,worst

def fuse(psiA,nA,psiB,nB,ia,ib):
    # project party ia of A and ib of B onto normalized maximally entangled state
    TA=psiA.reshape((4,)*nA); TB=psiB.reshape((4,)*nB)
    T=np.tensordot(TA,TB,axes=0)  # nA+nB axes, A first
    # move axes ia and nA+ib to front
    axes=[ia,nA+ib]+[i for i in range(nA+nB) if i not in (ia,nA+ib)]
    T2=np.transpose(T,axes)
    M=T2.reshape(16,-1)
    # Bell vector: (1/2) sum_a |a>|a>
    bell=np.zeros(16,dtype=complex)
    for a in range(4): bell[a*4+a]=0.5
    out=(bell.conj()@M).reshape(-1)
    nrm=np.linalg.norm(out)
    return out/nrm, nA+nB-2

psi=ame44()
print('AME(4,4) dev:', reduce_dev(psi.reshape(-1),4,4,2))

# fuse two AME(4,4) states on parties (3 of A, 0 of B)
p6,n6=fuse(psi,4,psi,4,3,0)
print('fused to',n6,'parties; norm',np.linalg.norm(p6))
print('AME(6,4) dev:', reduce_dev(p6,n6,4,3))

# fuse the 6-party state with another AME(4,4) on parties (5 of the 6-party state, 0 of the new block)
p8,n8=fuse(p6,6,psi,4,5,0)
print('fused to',n8,'parties; norm',np.linalg.norm(p8))
print('AME(8,4) dev:', reduce_dev(p8,n8,4,4))
