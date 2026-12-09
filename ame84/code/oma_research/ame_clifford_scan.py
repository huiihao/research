import numpy as np, itertools, time, sys
from itertools import combinations
import ame_fullopt as A
subs=A.subs; I=np.eye(256)/256
Astate=A.build_near().reshape((4,)*8).astype(np.complex128)
# ququart Pauli and Fourier, phase
X=np.zeros((4,4),dtype=complex)
for a in range(4): X[(a+1)%4,a]=1
Z=np.diag([1,1j,-1,-1j]).astype(complex)
w=np.exp(2j*np.pi/4)
F=np.array([[w**(a*b) for b in range(4)] for a in range(4)],dtype=complex)/2
P=np.diag([1,1j,1,-1j]).astype(complex)
gens=[X,Z,F,P]
def norm_phase(U):
    U=U.copy(); nz=np.flatnonzero(np.abs(U)>1e-8)
    if len(nz)==0: return U
    U=U/U.flat[nz[0]]; return U
def key(U):
    return np.round(norm_phase(U).ravel(),10).tobytes()
group={}; frontier=[np.eye(4,dtype=complex)]
group[key(np.eye(4,dtype=complex))]=np.eye(4,dtype=complex)
while frontier:
    new=[]
    for U in frontier:
        for G in gens:
            V=norm_phase(G@U); k=key(V)
            if k not in group:
                group[k]=V; new.append(V)
    frontier=new
G=list(group.values())
print('group size',len(G),flush=True)
def apply_all(U,T):
    # apply U to every party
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
t0=time.time(); best=None; cands=0
for gi,U in enumerate(G):
    V=apply_all(U,Astate)
    T=(Astate+V); T=T/np.linalg.norm(T)
    d=devs(T); tot=sum(x[0] for x in d)
    if best is None or tot<best[0]: best=(tot,gi,d[0],d[1])
    if sum(1 for x in d if x[0]<1e-9)>=34:
        cands+=1; print('CAND',gi,'tot',tot,'worst',d[0],'second',d[1],flush=True)
    if gi%48==0: print('gi',gi,'best',best,'t',time.time()-t0,flush=True)
print('DONE group',len(G),'cands',cands,'best',best,flush=True)
