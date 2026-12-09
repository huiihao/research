"""U(64) table for the homotopy classes: identity, Haar, transported starts.

For each rank-64 P: W = top-64 eigenvectors; state M = W U^T / 8.
Total 35-cut loss = (5 inside-S cut deviations, fixed by P) + (30 mixed-cut loss, U).
"""
import numpy as np, torch, sys, time
from itertools import combinations
from scipy.linalg import logm
torch.set_default_dtype(torch.float64)

subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
S5=(0,1,2,3,5); comp=[k for k in range(8) if k not in S5]; pos={p:i for i,p in enumerate(list(S5)+comp)}
def classify(T):
    Tc=tuple(sorted(set(range(8))-set(T)))
    return 'inside' if (set(T)<=set(S5) or set(Tc)<=set(S5)) else 'mixed'
mixed=[T for T in subs if classify(T)=='mixed']
inside=[T for T in subs if classify(T)=='inside']
I256=torch.eye(256,dtype=torch.complex128)/256

def inside_sum(P):
    rho=(P/64.0).reshape((4,)*10); s=0.0
    for k in range(5):
        rest=[i for i in range(5) if i!=k]
        Q=rho.transpose(*rest,k,*[5+i for i in rest],5+k).reshape(256,4,256,4)
        m=np.einsum('arbr->ab',Q)
        s+=float(np.linalg.norm(m-np.eye(256)/256)**2)
    return s

def make_loss(Wt):
    def loss30(Ut):
        M=Wt@Ut.T/8.0; T=M.reshape(4,4,4,4,4,4,4,4)
        L=torch.tensor(0.0,dtype=torch.float64)
        for cut in mixed:
            perm=[pos[p] for p in cut]+[pos[p] for p in range(8) if p not in cut]
            A=T.permute(perm).reshape(256,256)
            rho=A@A.conj().T
            L=L+((rho-I256).abs()**2).sum()
        return L
    return loss30

def param(A,B):
    H=(A+A.T)/2 + 1j*(B-B.T)/2
    return torch.linalg.matrix_exp(1j*H)

def U_from_np(U):
    H0=-1j*logm(U); return H0.real.copy(),H0.imag.copy()

classes=[('P0', 'P0.npy','M0.npy'),
         ('t0.05','homotopy_P_t0.05_s0.npy','homotopy_M_t0.05_s0.npy'),
         ('t0.15_s0','homotopy_P_t0.15_s0.npy','homotopy_M_t0.15_s0.npy'),
         ('t0.15_s1','homotopy_P_t0.15_s1.npy','homotopy_M_t0.15_s1.npy'),
         ('t0.3','homotopy_P_t0.3_s0.npy','homotopy_M_t0.3_s0.npy'),
         ('t0.5','homotopy_P_t0.5_s0.npy','homotopy_M_t0.5_s0.npy')]
steps=int(sys.argv[1]) if len(sys.argv)>1 else 80
print(f'{"class":10s} {"L_A":>10s} {"inside/256":>11s} | {"I":>9s} {"Haar":>9s} {"transp":>9s} | {"best total":>11s}')
for name,Pf,Mf in classes:
    P=np.load(Pf); w,V=np.linalg.eigh(P); W=V[:,np.argsort(w)[-64:]]
    Wt=torch.tensor(W,dtype=torch.complex128); loss30=make_loss(Wt)
    import proj
    LA=proj.constraint_loss(P)
    ins=inside_sum(P)
    starts=[('I',np.eye(64,dtype=complex))]
    rng=np.random.default_rng(0)
    starts.append(('Haar',np.linalg.qr(rng.standard_normal((64,64))+1j*rng.standard_normal((64,64)))[0]))
    if Mf is not None:
        Mt=np.load(Mf); U0=(8.0*(W.conj().T@Mt)).T
        Uu,sv,Vh=np.linalg.svd(U0); starts.append(('transp',Uu@Vh))
    res={}
    for nm,U0 in starts:
        A0,B0=U_from_np(U0)
        A=torch.tensor(A0,requires_grad=True); B=torch.tensor(B0,requires_grad=True)
        opt=torch.optim.Adam([A,B],lr=0.02)
        for it in range(steps):
            opt.zero_grad(); L=loss30(param(A,B)); L.backward(); opt.step()
        with torch.no_grad():
            L=float(loss30(param(A,B)))*256
        res[nm]=L
    best=min(res.values()); bestnm=[k for k,v in res.items() if v==best][0]
    print(f'{name:10s} {LA:10.3e} {ins*256:11.6f} | {res.get("I",float("nan")):9.5f} '
          f'{res.get("Haar",float("nan")):9.5f} {res.get("transp",float("nan")):9.5f} | '
          f'{ins*256+best:11.6f} ({bestnm})',flush=True)
    # save best state for this class
    if bestnm=='I': Ubest=np.eye(64,dtype=complex)
    elif bestnm=='Haar': Ubest=[U for nm,U in starts if nm=='Haar'][0]
    else: Ubest=[U for nm,U in starts if nm=='transp'][0]
    # re-optimise best start to get the final U
    A0,B0=U_from_np(Ubest)
    A=torch.tensor(A0,requires_grad=True); B=torch.tensor(B0,requires_grad=True)
    opt=torch.optim.Adam([A,B],lr=0.02)
    for it in range(steps):
        opt.zero_grad(); L=loss30(param(A,B)); L.backward(); opt.step()
    with torch.no_grad():
        U=param(A,B).numpy(); M=(W@U.T)/8.0
    np.save(f'bestU_{name}.npy',U); np.save(f'bestState_{name}.npy',M.reshape(-1))
print('done')
