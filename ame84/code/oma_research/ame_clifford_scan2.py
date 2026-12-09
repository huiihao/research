import numpy as np, time
from itertools import combinations
import ame_fullopt as A
subs=A.subs; I=np.eye(256)/256
Astate=A.build_near().reshape((4,)*8).astype(np.complex128)
X=np.zeros((4,4),dtype=complex)
for a in range(4): X[(a+1)%4,a]=1
Z=np.diag([1,1j,-1,-1j]).astype(complex)
w=1j
F=np.array([[w**(a*b) for b in range(4)] for a in range(4)],dtype=complex)/2
M3=np.array([[1 if j==(3*k)%4 else 0 for k in range(4)] for j in range(4)],dtype=complex)
gens=[X,Z,F,M3]
def norm_phase(U):
    nz=np.flatnonzero(np.abs(U)>1e-8); return U/U.flat[nz[0]]
def key(U): return np.round(norm_phase(U).ravel(),8).tobytes()
group={key(np.eye(4,dtype=complex)):np.eye(4,dtype=complex)}
frontier=[np.eye(4,dtype=complex)]
while frontier:
    new=[]
    for U in frontier:
        for G in gens:
            V=norm_phase(G@U); k=key(V)
            if k not in group: group[k]=V; new.append(V)
    frontier=new
G=list(group.values()); print('group',len(G),flush=True)
def apply_all(U,T):
    for p in range(8):
        perm=[p]+[k for k in range(8) if k!=p]; inv=np.argsort(perm)
        T=(U@T.transpose(perm).reshape(4,-1)).reshape((4,)*8).transpose(inv)
    return T
def devs(T):
    out=[]
    for S in subs:
        cc=[k for k in range(8) if k not in S]
        M=T.transpose(list(S)+cc).reshape(256,256); rho=M@M.conj().T
        ev=np.linalg.eigvalsh(rho)
        out.append((float(np.linalg.norm(rho-I)**2),S,int((ev>1e-9).sum()),float(ev[-1])))
    out.sort(reverse=True); return out
t0=time.time(); best=None
for gi,U in enumerate(G):
    V=apply_all(U,Astate); T=Astate+V; T=T/np.linalg.norm(T)
    d=devs(T); tot=sum(x[0] for x in d); good=sum(1 for x in d if x[0]<1e-9)
    if best is None or tot<best[0]: best=(tot,gi,d[0],d[1])
    if good>=34 or tot<0.0117:
        print('CAND gi',gi,'tot',tot,'good',good,'worst',d[0],'second',d[1],flush=True)
print('DONE best',best,'t',time.time()-t0,flush=True)
