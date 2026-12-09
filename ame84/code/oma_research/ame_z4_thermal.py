import numpy as np, time, sys
import ame_z4_anneal as Z
N=65536
def diag(M):
    I=np.eye(256)
    devs=[]
    for si in range(Z.NS):
        W=M[si]@M[si].conj().T
        devs.append(float(np.sum(np.abs(W-256*I)**2))/65536**2)
    devs=np.array(devs)
    return devs
def run(init,iters,K,T0,T1,seed=1,histfile=None):
    rng=np.random.default_rng(seed)
    u=Z.build_jiyong_u() if init=='jiyong' else np.exp(2j*np.pi*rng.integers(0,4,N)/4)
    M=Z.state_from_u(u); E=Z.energy(M); best=E; bu=u.copy()
    hist=[]
    t0=time.time()
    print(f'[{init}] start E {E:.1f} loss {E/65536**2:.6f} ({E/65536**2*256:.3f}/256)',flush=True)
    for it in range(iters):
        T=T0*(T1/T0)**(it/max(1,iters-1))
        Dtot=Z.dtotal(M)
        bestci=np.argmin(Dtot,axis=1); bestD=Dtot[np.arange(N),bestci]
        idx=np.argsort(bestD)[:K]
        u2=u.copy(); u2[idx]*=np.array([1j,-1.0,-1j])[bestci[idx]]
        M2=Z.state_from_u(u2); E2=Z.energy(M2)
        dE=E2-E
        if dE<=0 or rng.random()<np.exp(-dE/T):
            u,M,E=u2,M2,E2
            if E<best: best=E; bu=u.copy()
        hist.append(E)
        if it%100==0:
            dv=diag(M); print(f'[{init}] it {it} T {T:.3e} E {E:.1f} loss {E/65536**2:.5f} ({E/65536**2*256:.3f}/256) best {best/65536**2*256:.3f}/256 goodcuts {(dv<1e-9).sum()} maxdev {dv.max():.5f} t {time.time()-t0:.1f}s',flush=True)
    np.save(f'D:/lefttosolve/oma-research/z4_thermal_best_{init}.npy',bu)
    np.save(f'D:/lefttosolve/oma-research/z4_thermal_hist_{init}.npy',np.array(hist))
    print(f'[{init}] DONE best {best/65536**2*256:.5f}/256',flush=True)
if __name__=='__main__':
    init=sys.argv[1]; iters=int(sys.argv[2]); K=int(sys.argv[3]); T0=float(sys.argv[4]); T1=float(sys.argv[5])
    run(init,iters,K,T0,T1)
