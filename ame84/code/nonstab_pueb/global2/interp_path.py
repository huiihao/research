"""Interpolation path P_stab -> P0 (both 5-party projectors on the same space).

mode project: for s in grid, P_s=(1-s)P_stab+s P0, rank-64 project, AP project onto
              the 4-uniform manifold; report L_A and distances; save P_interp_s*.
mode uopt:    for each saved P, run U(64) Adam from I, Haar, near-solution-transported,
              stabilizer-transported starts; report 30-mixed-cut losses.
usage: python interp_path.py project|uopt [steps]
"""
import numpy as np, torch, sys, time, os
from itertools import combinations
from scipy.linalg import logm
import proj
torch.set_default_dtype(torch.float64)

subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
S5=(0,1,2,3,5); comp=[k for k in range(8) if k not in S5]; pos={p:i for i,p in enumerate(list(S5)+comp)}
def classify(T):
    Tc=tuple(sorted(set(range(8))-set(T)))
    return 'inside' if (set(T)<=set(S5) or set(Tc)<=set(S5)) else 'mixed'
mixed=[T for T in subs if classify(T)=='mixed']
I256=torch.eye(256,dtype=torch.complex128)/256
grid=[0.0,0.2,0.4,0.5,0.6,0.8,1.0]
Pstab=np.load('P_stab.npy'); P0=np.load('../global/P0.npy')
M0ns=np.load('../global/M0.npy'); Mstab=np.load('M_stab.npy')

def loss30_factory(W):
    Wt=torch.tensor(W,dtype=torch.complex128)
    def loss30(Ut):
        M=Wt@Ut.T/8.0; T=M.reshape(4,4,4,4,4,4,4,4)
        L=torch.tensor(0.0,dtype=torch.float64)
        for cut in mixed:
            perm=[pos[p] for p in cut]+[pos[p] for p in range(8) if p not in cut]
            A=T.permute(perm).reshape(256,256); rho=A@A.conj().T
            L=L+((rho-I256).abs()**2).sum()
        return L
    return loss30
def param(A,B):
    return torch.linalg.matrix_exp(1j*((A+A.T)/2 + 1j*(B-B.T)/2))
def U_from_np(U):
    H0=-1j*logm(U); return H0.real.copy(),H0.imag.copy()
def polar(U):
    Uu,sv,Vh=np.linalg.svd(U); return Uu@Vh
def adam(loss30,U0,steps):
    A0,B0=U_from_np(U0)
    A=torch.tensor(A0,requires_grad=True); B=torch.tensor(B0,requires_grad=True)
    opt=torch.optim.Adam([A,B],lr=0.02)
    for it in range(steps):
        opt.zero_grad(); L=loss30(param(A,B)); L.backward(); opt.step()
    with torch.no_grad():
        return float(loss30(param(A,B)))*256, param(A,B).numpy()

if __name__=='__main__':
    mode=sys.argv[1]; steps=int(sys.argv[2]) if len(sys.argv)>2 else 60
    if mode=='project':
        for s in grid:
            Ps=(1-s)*Pstab+s*P0
            P=proj.proj_R(Ps)
            LA=proj.constraint_loss(P)
            if s not in (0.0,1.0):
                for it in range(50):
                    P=proj.proj_R(proj.proj_A(P)); LA=proj.constraint_loss(P)
                    if LA<1e-9: break
            LA=proj.constraint_loss(P)
            d0=np.linalg.norm(P-P0); ds=np.linalg.norm(P-Pstab)
            print(f's={s:.2f} L_A={LA:.6e} dist_P0={d0:.5f} dist_Pstab={ds:.5f} projdev={np.linalg.norm(P@P-P):.2e}',flush=True)
            np.save(f'P_interp_s{s:.2f}.npy',P)
    else:
        for s in grid:
            f=f'P_interp_s{s:.2f}.npy'
            if not os.path.exists(f): continue
            P=np.load(f); w,V=np.linalg.eigh(P); W=V[:,np.argsort(w)[-64:]]
            loss30=loss30_factory(W)
            starts={'I':np.eye(64,dtype=complex),
                    'Haar':np.linalg.qr(np.random.default_rng(0).standard_normal((64,64))+1j*np.random.default_rng(1).standard_normal((64,64)))[0],
                    'NS':polar((8.0*(W.conj().T@M0ns)).T),
                    'stab':polar((8.0*(W.conj().T@Mstab)).T)}
            res={}
            for nm,U0 in starts.items():
                L,U=adam(loss30,U0,steps); res[nm]=L
            best=min(res.values()); bn=[k for k,v in res.items() if v==best][0]
            print(f"s={s:.2f} L_A={proj.constraint_loss(P):.3e} | I {res['I']:.5f} Haar {res['Haar']:.5f} "
                  f"NS {res['NS']:.5f} stab {res['stab']:.5f} | best {best:.6f} ({bn})",flush=True)
            # save the best U/state
            Lb,Ub=adam(loss30,starts[bn],steps); M=(W@Ub.T)/8.0
            np.save(f'interp_bestU_s{s:.2f}.npy',Ub); np.save(f'interp_bestState_s{s:.2f}.npy',M.reshape(-1))
print('done')
