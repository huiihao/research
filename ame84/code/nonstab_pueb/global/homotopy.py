"""Homotopy from the near-solution's 4-uniform subspace P0 under nonlocal
unitaries U(t)=exp(i t H) on the 5 S-parties, followed by AP projection.

usage: python homotopy.py t iters [seed]
Records final constraint loss, distance to P0, LU invariants (2-marginal spectra).
"""
import numpy as np, time, sys
import proj

t=float(sys.argv[1]); iters=int(sys.argv[2]); seed=int(sys.argv[3]) if len(sys.argv)>3 else 0
rng=np.random.default_rng(seed)
A=np.load(r'D:/lefttosolve/oma-research/sparse1024.npy').reshape((4,)*8); A=A/np.linalg.norm(A)
S5=(0,1,2,3,5); comp=[k for k in range(8) if k not in S5]
M=A.transpose(list(S5)+comp).reshape(1024,64)
P0=64.0*(M@M.conj().T)
# random Hermitian on the 5 S-parties
R=rng.standard_normal((1024,1024))+1j*rng.standard_normal((1024,1024)); H=(R+R.conj().T)/2
H=H/np.linalg.norm(H,2)
w,V=np.linalg.eigh(H)
wp,Vp=np.linalg.eigh(P0); W0=Vp[:,np.argsort(wp)[-64:]]
# W(t) = U(t) W0 = V exp(i t w) V^dag W0
coef=np.exp(1j*t*w)
Wt=V@(coef[:,None]*(V.conj().T@W0))
P=Wt@Wt.conj().T
U_T0=8.0*(W0.conj().T@M); Uns=U_T0.T
Mt=Wt@Uns.T/8.0   # transported 8-party state flattening (range P_t)
print(f't={t} seed={seed}: initial constraint loss {proj.constraint_loss(P):.6e}',flush=True)
t0=time.time()
for it in range(iters):
    P=proj.proj_R(proj.proj_A(P))
    L=proj.constraint_loss(P)
    if it%10==0: print(f'  it {it} L_A {L:.6e} t {time.time()-t0:.0f}s',flush=True)
    if L<1e-10: break
L=proj.constraint_loss(P)
print(f'FINAL t={t} iters={it+1} L_A {L:.6e}  dist to P0 {np.linalg.norm(P-P0):.6f} '
      f' projdev {np.linalg.norm(P@P-P):.2e}',flush=True)
np.save(rf'D:/lefttosolve/agents/nonstab_pueb/global/homotopy_P_t{t}_s{seed}.npy',P)
np.save(rf'D:/lefttosolve/agents/nonstab_pueb/global/homotopy_M_t{t}_s{seed}.npy',Mt)
np.save(rf'D:/lefttosolve/agents/nonstab_pueb/global/homotopy_W0_t{t}_s{seed}.npy',W0)
# LU invariants: 2-marginal spectra of rho=P/64
rho=P/64.0
def inv(rho):
    R=rho.reshape((4,)*10)
    out=[]
    for i in range(5):
        for j in range(i+1,5):
            keep=[i,j]; rest=[k for k in range(5) if k not in keep]
            axes=keep+rest+[5+k for k in keep]+[5+r for r in rest]
            Q=R.transpose(*axes).reshape(16,64,16,64)
            m=np.einsum('arbr->ab',Q)
            out.append(np.linalg.eigvalsh((m+m.conj().T)/2))
    return np.array(out)
I0=inv(P0); I1=inv(P)
print('2-marginal spectra change (max abs):',np.max(np.abs(I0-I1)))
