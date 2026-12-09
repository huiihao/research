import numpy as np, itertools, time, sys
from itertools import combinations
# parties: party i = bits (2i, 2i+1)
party_bits=[(2*i,2*i+1) for i in range(8)]
subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
NS=len(subs)
# precompute pidx,qidx,cellx,invcell
pidx=np.zeros((NS,65536),dtype=np.int32); qidx=np.zeros((NS,65536),dtype=np.int32)
cellx=np.zeros((NS,65536),dtype=np.int32); invcell=np.zeros((NS,65536),dtype=np.int32)
xs=np.arange(65536,dtype=np.int64)
for si,S in enumerate(subs):
    comp=[p for p in range(8) if p not in S]
    sb=[b for p in S for b in party_bits[p]]; cb=[b for p in comp for b in party_bits[p]]
    p=np.zeros(65536,dtype=np.int64); q=np.zeros(65536,dtype=np.int64)
    for k,pos in enumerate(sb): p |= ((xs>>pos)&1)<<k
    for k,pos in enumerate(cb): q |= ((xs>>pos)&1)<<k
    pidx[si]=p; qidx[si]=q; cellx[si]=p*256+q
    inv=np.empty(65536,dtype=np.int32); inv[cellx[si]]=np.arange(65536,dtype=np.int32); invcell[si]=inv
I=np.eye(256,dtype=np.complex128)
def build_jiyong_u():
    mul=[[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]]
    G=[[0,0,1,0,1,2,2,1],[0,0,2,2,1,1,1,0],[1,2,0,3,2,0,1,3],[0,2,3,0,1,0,3,1],
       [1,1,2,1,0,1,0,2],[2,1,0,0,1,0,3,1],[2,1,1,3,0,3,0,0],[1,0,3,1,2,1,0,0]]
    def tr4(x): return 1 if x in (2,3) else 0
    X=np.array(list(itertools.product(range(4),repeat=8)),dtype=np.int64)
    u=np.zeros(65536,dtype=np.complex128)
    for idx,x in enumerate(X):
        qv=0
        for i in range(8):
            for j in range(i+1,8): qv^=mul[G[i][j]][mul[x[i]][x[j]]]
        u[idx]=(-1.0)**tr4(qv)
    return u
def state_from_u(u):
    M=[None]*NS
    for si in range(NS): M[si]=u[invcell[si]].reshape(256,256)
    return M
def energy(M):
    E=0.0
    for si in range(NS):
        W=M[si]@M[si].conj().T
        E+=np.sum(np.abs(W-256*I)**2)
    return float(E)
def dmat(M,W):
    B=(W-256*I)@M
    out=[]
    for c,K in ((1j,1020.0),(-1.0,2040.0),(-1j,1020.0)):
        D=4*np.real((c-1)*M*np.conj(B))+K
        out.append(D.ravel())
    return out
def dtotal(M):
    Dtot=np.zeros((65536,3))
    for si in range(NS):
        W=M[si]@M[si].conj().T
        Ds=dmat(M[si],W)
        for ci in range(3): Dtot[:,ci]+=Ds[ci][cellx[si]]
    return Dtot
def run(init='jiyong',iters=50,K=512,tol=100.0,seed=1):
    rng=np.random.default_rng(seed)
    u=build_jiyong_u() if init=='jiyong' else np.exp(2j*np.pi*rng.integers(0,4,65536)/4)
    M=state_from_u(u); E=energy(M); best=E
    print(f'[{init}] start E {E:.6f} loss {E/65536**2:.6f} ({E/65536**2*256:.4f}/256)',flush=True)
    t0=time.time()
    for it in range(iters):
        Dtot=dtotal(M)
        bestci=np.argmin(Dtot,axis=1); bestD=Dtot[np.arange(65536),bestci]
        idx=np.argsort(bestD)
        k=K
        while True:
            sel=idx[:k]
            sel=sel[bestD[sel]<-tol]
            if len(sel)==0:
                k=0; break
            u2=u.copy(); u2[sel]*=np.array([1j,-1.0,-1j])[bestci[sel]]
            M2=state_from_u(u2); E2=energy(M2)
            if E2<E-1e-9: u=u2; M=M2; E=E2; break
            k//=2
            if k<1: break
        if E<best: best=E
        if it%2==0 or k==0:
            print(f'[{init}] it {it} E {E:.6f} loss {E/65536**2:.6f} ({E/65536**2*256:.4f}/256) best {best:.6f} flips {len(sel) if k else 0} t {time.time()-t0:.1f}s',flush=True)
        if k==0 and len(idx)==0: break
    print(f'[{init}] DONE E {E:.8f} best {best:.8f} ({best/65536**2*256:.5f}/256)',flush=True)
    np.save('D:/lefttosolve/oma-research/z4_u_best.npy',u)
if __name__=='__main__':
    init=sys.argv[1]; iters=int(sys.argv[2]); K=int(sys.argv[3]); tol=float(sys.argv[4])
    run(init,iters,K,tol)
