import numpy as np
from itertools import combinations

def gadd(a,b): return a ^ b
mul = [[0]*4 for _ in range(4)]
log = {1:0,2:1,3:2}; pw={0:1,1:2,2:3}
for a in range(4):
    for b in range(4):
        mul[a][b] = 0 if (a==0 or b==0) else pw[(log[a]+log[b])%3]

def ame44():
    psi=np.zeros((4,)*4,dtype=complex)
    for x in range(4):
        for y in range(4):
            psi[x,y,gadd(x,y),gadd(x,mul[2][y])]=0.25
    return psi

def ame_dev(psi,n=8,d=4):
    T=psi.reshape((d,)*n)
    total=0.0; worst=(0.0,None)
    for S in combinations(range(n),4):
        comp=[i for i in range(n) if i not in S]
        T2=np.transpose(T,list(S)+comp)
        A=T2.reshape(d**4,-1)
        rho=A@A.conj().T
        dev=float(np.linalg.norm(rho-np.eye(d**4)/d**4)**2)
        total+=dev
        if dev>worst[0]: worst=(dev,S)
    return total,worst

def apply_gate(psi,U):
    T=psi.reshape((4,)*8)
    Tp=np.transpose(T,(3,4,0,1,2,5,6,7))
    M=Tp.reshape(16,-1)
    M2=U@M
    Tn=M2.reshape((4,4,4,4,4,4,4,4))
    return np.transpose(Tn,(2,3,4,0,1,5,6,7)).reshape(-1)

psi=ame44()
psi8=np.kron(psi,psi).reshape((4,)*8).reshape(-1)

# candidate unitaries on the 16-dim (party3, party4) pair
cands={}
cands['I']=np.eye(16)
swap=np.zeros((16,16),dtype=complex)
for a in range(4):
    for b in range(4):
        swap[a*4+b, b*4+a]=1
cands['SWAP']=swap
# permutation matrices from the AME(4,4) state under the 3 pairings
from itertools import permutations
# A[row=(p0,p1), col=(p2,p3)]
def perm_from_state(pairA,pairB):
    P=np.zeros((16,16),dtype=complex)
    for x in range(4):
        for y in range(4):
            coords=[x,y,gadd(x,y),gadd(x,mul[2][y])]
            row=coords[pairA[0]]*4+coords[pairA[1]]
            col=coords[pairB[0]]*4+coords[pairB[1]]
            P[row,col]=1
    return P
cands['P01_23']=perm_from_state((0,1),(2,3))
cands['P02_13']=perm_from_state((0,2),(1,3))
cands['P03_12']=perm_from_state((0,3),(1,2))
# Fourier on each qudit: F4[a,b]=i^{ab}/2
F=np.array([[1j**(a*b) for b in range(4)] for a in range(4)])/2
cands['F4_on_right']=np.kron(np.eye(4),F)
cands['F4_on_left']=np.kron(F,np.eye(4))
cands['F4_both']=np.kron(F,F)
# controlled phase i^{ab}
CZ=np.diag([1j**(a*b) for a in range(4) for b in range(4)])
cands['CZ']=CZ
# random Haar
rng=np.random.default_rng(1)
Z=rng.normal(size=(16,16))+1j*rng.normal(size=(16,16))
Q,_=np.linalg.qr(Z); cands['random']=Q

print('baseline (I):', ame_dev(psi8))
for name,U in cands.items():
    p=apply_gate(psi8,U)
    tot,worst=ame_dev(p)
    print(f'{name:12s} total={tot:.6f} worst={worst[0]:.6f} at {worst[1]} norm={np.linalg.norm(p):.6f}')
