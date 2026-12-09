"""Homotopy from the ten-qubit stabilizer anchor P_stab:
U(t)=exp(i t H) on the 5 parties, then AP projection onto the 4-uniform manifold.

usage: python homotopy2.py t iters [seed]
Saves P_final, M_transported = U(t) W_stab / 8.
"""
import numpy as np, time, sys
import proj

t=float(sys.argv[1]); iters=int(sys.argv[2]); seed=int(sys.argv[3]) if len(sys.argv)>3 else 0
rng=np.random.default_rng(seed)
P0=np.load('P_stab.npy'); W0=np.load('W_stab.npy')
R=rng.standard_normal((1024,1024))+1j*rng.standard_normal((1024,1024)); H=(R+R.conj().T)/2
H=H/np.linalg.norm(H,2)
w,V=np.linalg.eigh(H)
coef=np.exp(1j*t*w)
Wt=V@(coef[:,None]*(V.conj().T@W0))
Mt=Wt/8.0
P=Wt@Wt.conj().T
print(f't={t} seed={seed}: initial constraint loss {proj.constraint_loss(P):.6e}',flush=True)
t0=time.time()
for it in range(iters):
    P=proj.proj_R(proj.proj_A(P))
    L=proj.constraint_loss(P)
    if it%20==0: print(f'  it {it} L_A {L:.6e} t {time.time()-t0:.0f}s',flush=True)
    if L<1e-11: break
L=proj.constraint_loss(P)
print(f'FINAL t={t}: L_A {L:.6e} dist_to_Pstab {np.linalg.norm(P-P0):.6f} projdev {np.linalg.norm(P@P-P):.2e}',flush=True)
np.save(f'P_stab_t{t}_s{seed}.npy',P)
np.save(f'M_stab_t{t}_s{seed}.npy',Mt)
def inv(P):
    rho=(P/64.0).reshape((4,)*10); out=[]
    for i in range(5):
        for j in range(i+1,5):
            keep=[i,j]; rest=[k for k in range(5) if k not in keep]
            axes=keep+rest+[5+k for k in keep]+[5+r for r in rest]
            Q=rho.transpose(*axes).reshape(16,64,16,64)
            m=np.einsum('arbr->ab',Q)
            out.append(np.linalg.eigvalsh((m+m.conj().T)/2))
    return np.array(out)
I0=np.load('inv_stab.npy')
print('2-marginal spectra change vs P_stab:',np.max(np.abs(inv(P)-I0)))
