"""Exact Z4-Weyl union screen on the GF(4)/16-qubit graph seed.

For L=2: |psi> = |G> + z W|G>, z = t e^{i phi}, W = tensor_i X_4^{a_i} Z_4^{b_i}.
At a flat cut A (4|4), V_A = 16 M_G(A) is unitary.  The relative unitary is
    U_A = V_A conj(W_B) V_A^dag W_A^dag,
and the union is flat at A iff z conj(U_A) + conj(z) U_A is proportional to I.
With U_A^2 = zeta_A I this is solvable (phi = -arg(-conj(zeta_A))/2) and the
required phi is cut-independent iff zeta_A is the same for all flat cuts.
Screen: check U_A^2 = zeta_A I for every flat cut and zeta_A constant.
Then scan t for passers, record failing-cut deviation and rank.

usage: python z4screen.py [nrandom] [nworkers]
"""
import numpy as np, itertools, sys, time
from itertools import combinations
subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
I256=np.eye(256,dtype=complex)/256
# Z4 Weyl matrices
X=np.array([[1 if (a+1)%4==b else 0 for b in range(4)] for a in range(4)],dtype=complex)
Z=np.diag([1,1j,-1,-1j]).astype(complex)
Mloc={(a,b):np.linalg.matrix_power(X,a)@np.linalg.matrix_power(Z,b) for a in range(4) for b in range(4)}

psi=np.load('D:/lefttosolve/oma-research/site_gf4_graph34.npy').reshape((4,)*8).astype(complex)
psi/=np.linalg.norm(psi)
def flat(T,S):
    comp=[k for k in range(8) if k not in S]
    return T.transpose(list(S)+comp).reshape(256,256)
dev0={}
for S in subs:
    M=flat(psi,S); rho=M@M.conj().T
    dev0[S]=float(np.linalg.norm(rho-I256)**2)
FLAT=[S for S in subs if dev0[S]<1e-12]
FAIL=[S for S in subs if dev0[S]>1e-12]
print('flat cuts',len(FLAT),'failing',FAIL,flush=True)
V={S:16.0*flat(psi,S) for S in FLAT}
for S in FLAT:
    assert np.linalg.norm(V[S]@V[S].conj().T-np.eye(256))<1e-9

def mat_of(vec,parties):
    """tensor product of 4x4 matrices vec[p] on the given 4 parties"""
    out=np.array([[1.0+0j]])
    for p in parties:
        out=np.kron(out,vec[p])
    return out

def apply_word(psi,a,b):
    T=psi.copy()
    for i in range(8):
        perm=[i]+[k for k in range(8) if k!=i]; inv=np.argsort(perm)
        T=(Mloc[(a[i]%4,b[i]%4)]@T.transpose(perm).reshape(4,-1)).reshape((4,)*8).transpose(inv)
    return T

def screen(a,b):
    """return (passes, zeta, maxdev)"""
    zetas=[]; maxdev=0.0
    for S in FLAT:
        compA=[k for k in range(8) if k not in S]
        WA=mat_of([Mloc[(a[i]%4,b[i]%4)] for i in range(8)],S)
        WB=mat_of([Mloc[(a[i]%4,b[i]%4)] for i in range(8)],compA)
        U=V[S]@(WB.conj())@(V[S].conj().T)@(WA.conj().T)
        U2=U@U
        zeta=np.trace(U2)/256.0
        dev=float(np.linalg.norm(U2-zeta*np.eye(256)))
        maxdev=max(maxdev,dev)
        if dev>1e-7: return False,None,maxdev
        zetas.append(zeta)
    z0=zetas[0]
    if max(abs(z-z0) for z in zetas)>1e-7: return False,None,maxdev
    return True,z0,maxdev

def full_devs(T):
    out=[]
    for S in subs:
        M=flat(T,S); rho=M@M.conj().T
        out.append((S,float(np.linalg.norm(rho-I256)**2)))
    return out

def scan_t(a,b,zeta,nt=41):
    phi=-np.angle(-np.conj(zeta))/2.0
    psiW=apply_word(psi,a,b)
    best=(1e9,None,None,None)
    for t in np.concatenate([np.linspace(0,1,nt),np.linspace(1.03,4,nt)]):
        psi2=psi + t*np.exp(1j*phi)*psiW
        psi2=psi2/np.linalg.norm(psi2)
        T=psi2.reshape((4,)*8)
        S=FAIL[0]; comp=[k for k in range(8) if k not in S]
        M=T.transpose(list(S)+comp).reshape(256,256)
        rho=M@M.conj().T
        d=float(np.linalg.norm(rho-I256)**2)
        if d<best[0]:
            sv=np.linalg.svd(M,compute_uv=False)
            best=(d,int((sv>1e-6).sum()),t,phi)
    return best

def cand_list(nrandom):
    cands=[]
    # single party
    for p in range(8):
        for a in range(4):
            for b in range(4):
                if a==0 and b==0: continue
                av=[0]*8; bv=[0]*8; av[p]=a; bv[p]=b
                cands.append((tuple(av),tuple(bv),'1p'))
    # two party
    for p,q in combinations(range(8),2):
        for a1 in range(4):
            for b1 in range(4):
                if a1==0 and b1==0: continue
                for a2 in range(4):
                    for b2 in range(4):
                        if a2==0 and b2==0: continue
                        av=[0]*8; bv=[0]*8
                        av[p],bv[p]=a1,b1; av[q],bv[q]=a2,b2
                        cands.append((tuple(av),tuple(bv),'2p'))
    rng=np.random.default_rng(7)
    for _ in range(nrandom):
        k=int(rng.integers(3,9)); qs=rng.choice(8,size=k,replace=False)
        av=[0]*8; bv=[0]*8; tp=0
        for p in qs:
            a,b=int(rng.integers(4)),int(rng.integers(4))
            av[p],bv[p]=a,b; tp+=1
        cands.append((tuple(av),tuple(bv),'r'))
    return cands

if __name__=='__main__':
    nr=int(sys.argv[1]) if len(sys.argv)>1 else 300
    cands=cand_list(nr)
    print('candidates',len(cands),flush=True)
    t0=time.time(); passers=[]
    for i,(a,b,tag) in enumerate(cands):
        ok,zeta,md=screen(a,b)
        if ok: passers.append((a,b,zeta,tag))
        if i%500==0: print(f'  {i}/{len(cands)} passers {len(passers)} t {time.time()-t0:.0f}s',flush=True)
    print('SCREEN DONE passers',len(passers),'t',time.time()-t0,flush=True)
    from collections import Counter
    print('passer tags',Counter(p[3] for p in passers),flush=True)
    passers.sort(key=lambda p: (sum(1 for x in p[0] if x)+(sum(1 for x in p[1] if x)), p[3]))
    scanlist=passers[:400]
    print('scanning first',len(scanlist),'of',len(passers),'passers',flush=True)
    results=[]
    for (a,b,zeta,tag) in scanlist:
        d,rk,t,phi=scan_t(a,b,zeta)
        results.append((d,rk,t,a,b,zeta,tag))
    results.sort(key=lambda x:x[0])
    print('BEST',[(round(r[0]*256,4),r[1],r[6]) for r in results[:10]],flush=True)
    if results:
        d,rk,t,a,b,zeta,tag=results[0]
        phi=-np.angle(-np.conj(zeta))/2.0
        psiW=apply_word(psi,np.array(a),np.array(b))
        psi2=psi+t*np.exp(1j*phi)*psiW; psi2/=np.linalg.norm(psi2)
        dd=full_devs(psi2.reshape((4,)*8))
        print('VERIFY best: total %.6f/256 max %.6f/256 good %d/35'%(
            sum(x[1] for x in dd)*256,max(x[1] for x in dd)*256,
            sum(1 for x in dd if x[1]<1e-12)),flush=True)
        for S,v in sorted(dd,key=lambda x:-x[1])[:4]:
            print('   ',S,round(v*256,6),'/256')
        np.save('D:/lefttosolve/agents/nonstab_pueb/union_q/z4_best_state.npy',psi2)
        np.savez('D:/lefttosolve/agents/nonstab_pueb/union_q/z4_best_config.npz',
                 a=np.array(a),b=np.array(b),zeta=zeta,t=t,phi=phi,devs=np.array([v for _,v in dd]))
