import torch, numpy as np, time, sys
import ame_fullopt as A
subs=A.subs; N=65536
I=torch.eye(256,dtype=torch.complex128)/256
def loss_from_P(P):
    p=torch.complex(P[:N],P[N:])
    psi=p/p.norm(); T=psi.reshape((4,)*8); L=0
    for S in subs:
        comp=[k for k in range(8) if k not in S]
        M=T.permute(*S,*comp).reshape(256,256); rho=M@M.conj().T
        L=L+((rho-I).abs()**2).sum()
    return L
def make_operator(init,seed=0):
    torch.manual_seed(seed)
    psi=torch.tensor(init,dtype=torch.complex128).reshape(-1)
    P=torch.cat([psi.real,psi.imag]).clone().requires_grad_(True)
    L=loss_from_P(P)
    g=torch.autograd.grad(L,P,create_graph=True)[0]
    print('loss',float(L),'g norm',float(g.norm()),flush=True)
    def matvec(v):
        V=torch.tensor(v,dtype=torch.float64)
        hv=torch.autograd.grad((g*V).sum(),P,retain_graph=True)[0]
        return hv.numpy()
    return matvec
if __name__=='__main__':
    which=sys.argv[1]; k=int(sys.argv[2])
    init=A.build_jiyong() if which=='jiyong' else A.build_near()
    mv=make_operator(init)
    import scipy.sparse.linalg as sla
    op=sla.LinearOperator((2*N,2*N),matvec=mv,dtype=np.float64)
    t0=time.time()
    vals,vecs=sla.eigsh(op,k=k,which='SA',tol=1e-6,maxiter=300)
    print('eigenvalues',vals,'time',time.time()-t0,flush=True)
    idx=np.argsort(vals); vals=vals[idx]; vecs=vecs[:,idx]
    np.save(f'D:/lefttosolve/oma-research/hess_{which}_vals.npy',vals)
    np.save(f'D:/lefttosolve/oma-research/hess_{which}_vec0.npy',vecs[:,0])
