import numpy as np, time, sys
import ame_z4_anneal as Z
N=65536
PH=np.array([1j,-1.0,-1j])
def run(reps=8,iters=300,K=256,Tmax=1e9,Tmin=1e3,seed=1,init='random'):
    rng=np.random.default_rng(seed)
    Ts=np.geomspace(Tmax,Tmin,reps); bet=1/Ts
    states=[]; Ms=[]; Es=[]
    for r in range(reps):
        if init=='jiyong' and r==0: u=Z.build_jiyong_u()
        else: u=np.exp(2j*np.pi*rng.integers(0,4,N)/4)
        M=Z.state_from_u(u); E=Z.energy(M); states.append(u); Ms.append(M); Es.append(E)
    Es=np.array(Es); best=Es.min(); bi=int(Es.argmin()); bu=states[bi].copy(); t0=time.time()
    print('temps',Ts,flush=True)
    for it in range(iters):
        for r in range(reps):
            Dtot=Z.dtotal(Ms[r])
            bci=np.argmin(Dtot,axis=1); bD=Dtot[np.arange(N),bci]
            idx=np.argsort(bD)[:K]
            u2=states[r].copy(); u2[idx]*=PH[bci[idx]]
            M2=Z.state_from_u(u2); E2=Z.energy(M2)
            dE=E2-Es[r]
            if dE<=0 or rng.random()<np.exp(-dE/Ts[r]):
                states[r]=u2; Ms[r]=M2; Es[r]=E2
                if E2<best: best=E2; bu=u2.copy()
        for r in range(reps-1):
            d=(bet[r]-bet[r+1])*(Es[r]-Es[r+1])
            if d>=0 or rng.random()<np.exp(d):
                states[r],states[r+1]=states[r+1],states[r]
                Ms[r],Ms[r+1]=Ms[r+1],Ms[r]
                Es[r],Es[r+1]=Es[r+1],Es[r]
        if it%20==0:
            print(f'[{init}] it {it} best {best/65536**2*256:.4f}/256 Es/256 {np.round(Es/65536**2*256,3)} t {time.time()-t0:.1f}s',flush=True)
    np.save(f'D:/lefttosolve/oma-research/z4_pt_best_{init}.npy',bu)
    np.save(f'D:/lefttosolve/oma-research/z4_pt_Es_{init}.npy',Es)
    print(f'[{init}] DONE best {best/65536**2*256:.5f}/256',flush=True)
if __name__=='__main__':
    init=sys.argv[1]; iters=int(sys.argv[2]); reps=int(sys.argv[3]); K=int(sys.argv[4])
    run(reps,iters,K,init=init)
