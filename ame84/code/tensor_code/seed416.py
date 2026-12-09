import numpy as np
from itertools import combinations

# GF(16) with primitive polynomial x^4+x+1
def build_gf16():
    exp=[0]*30; log=[-1]*16; x=1
    for k in range(15):
        exp[k]=x; log[x]=k
        x<<=1
        if x&16: x^=19  # x^4 = x+1 -> reduction
    for k in range(15,30): exp[k]=exp[k-15]
    return exp,log
exp,log=build_gf16()
def gmul(a,b):
    if a==0 or b==0: return 0
    return exp[(log[a]+log[b])%15]

def ame416(alpha=2):
    psi=np.zeros((16,16,16,16),dtype=complex)
    for x in range(16):
        for y in range(16):
            psi[x,y,x^y,x^gmul(alpha,y)]=1/16
    return psi

def cuts8(T):
    subs=[]
    for S in combinations(range(8),4):
        if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
    I=np.eye(256)/256
    out=[]
    for S in subs:
        cc=[k for k in range(8) if k not in S]
        M=np.transpose(T,list(S)+cc).reshape(256,256)
        rho=M@M.conj().T
        out.append((float(np.linalg.norm(rho-I)**2),S))
    return out

psi=ame416()
# verify AME(4,16)
I16=np.eye(256)/256
dev=[]
for S in combinations(range(4),2):
    cc=[k for k in range(4) if k not in S]
    M=np.transpose(psi,list(S)+cc).reshape(256,256)
    rho=M@M.conj().T
    dev.append(np.linalg.norm(rho-I16)**2)
print('AME(4,16) 2-party deviations:',max(dev))

# split index i -> (i&3, i>>2)
psi8=psi.reshape((4,4,4,4,4,4,4,4))
ds=cuts8(psi8)
ds.sort(reverse=True)
tot=sum(d for d,S in ds)
print('seed split loss',tot,'(x256=%.3f)'%(tot*256))
print('num good',sum(1 for d,S in ds if d<1e-12))
for d,S in ds[:8]: print('   ',S,'%.4e'%d)
