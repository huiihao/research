import torch, numpy as np, time, sys
torch.set_default_dtype(torch.float64)
try: torch.set_num_threads(8)
except Exception: pass
import p16_family as F
from net_scan import gen_topology, contract as np_contract, ranks5, devs35, _subcache, psiO
from collections import Counter

P0=(F.build_P()/4.0).reshape((4,4,4,4)).astype(complex)   # MDS permutation tensor (theta=0)
onehot=np.zeros((4,4,4,4),dtype=complex); onehot[0,0,0,0]=1.0
P0torch=torch.tensor(P0); onehot_t=torch.tensor(onehot)
I=torch.eye(256,dtype=torch.complex128)/256

def make_tensor(phi):
    # enphase entry (0,0) by e^{i phi}
    return P0torch*(1-onehot_t) + torch.exp(1j*phi)*P0torch*onehot_t

def reduce_repeats_t(T,labels):
    labels=list(labels)
    while True:
        c=Counter(labels); reps=[l for l,n in c.items() if n>=2]
        if not reps: return T,labels
        lab=reps[0]
        pos=[k for k,l in enumerate(labels) if l==lab][:2]
        perm=pos+[k for k in range(len(labels)) if k not in pos]
        T=T.permute(*perm); rest=T.shape[2:]; d=T.shape[0]
        T=T.reshape(d,d,-1)
        # sum over the diagonal of the first two axes
        T=torch.diagonal(T,dim1=0,dim2=1)   # shape (prod_rest, d)
        T=T.sum(dim=-1)
        T=T.reshape(rest)
        labels=[l for k,l in enumerate(labels) if k not in pos]

def apply_u(T,U,leg):
    T2=torch.tensordot(U,T,dims=([1],[leg]))
    return torch.movedim(T2,0,leg)

def contract_t(tensors,bonds,phys,log):
    Tn=len(tensors)
    labs=[[('h',t*4+l) for l in range(4)] for t in range(Tn)]
    for k,(h1,h2) in enumerate(bonds):
        for t in range(Tn):
            for l in range(4):
                h=t*4+l
                if h==h1 or h==h2: labs[t][l]=('b',k)
    tens=[t for t in tensors]
    for t in range(Tn): tens[t],labs[t]=reduce_repeats_t(tens[t],labs[t])
    while len(tens)>1:
        best=None
        for i in range(len(tens)):
            for j in range(i+1,len(tens)):
                shared=[l for l in labs[i] if l in labs[j]]
                if not shared: continue
                out=[l for l in labs[i] if l not in shared]+[l for l in labs[j] if l not in shared]
                sz=4**len(out)
                if best is None or sz<best[0]: best=(sz,i,j,shared,out)
        if best is None: raise RuntimeError('disconnected')
        _,i,j,shared,out=best
        ai=[labs[i].index(l) for l in shared]; aj=[labs[j].index(l) for l in shared]
        T=torch.tensordot(tens[i],tens[j],dims=(ai,aj))
        newlab=[l for l in labs[i] if l not in shared]+[l for l in labs[j] if l not in shared]
        tens=[t for k,t in enumerate(tens) if k not in (i,j)]+[T]
        labs=[l for k,l in enumerate(labs) if k not in (i,j)]+[newlab]
    lab=labs[0]; ext=list(phys)+list(log); want=[('h',h) for h in ext]
    perm=[lab.index(w) for w in want]
    return torch.permute(tens[0],perm)

def loss35(S):
    S=S/S.norm()
    T=S.reshape((4,)*8); L=0.0; good=0; mx=0.0
    for W in _subcache:
        cc=[k for k in range(8) if k not in W]
        M=T.permute(*W,*cc).reshape(256,256); rho=M@M.conj().T
        d=((rho-I).abs()**2).sum(); L=L+d
    return L

def build_and_loss(bonds,phys,log,tensors,Es,Ulog):
    tens=[t for t in tensors]
    # apply bond unitaries to first endpoint
    first={}
    for k,(h1,h2) in enumerate(bonds):
        first.setdefault(h1,k)
        # if multiple bonds on same half-edge? each half-edge in one bond, so fine
    for k,(h1,h2) in enumerate(bonds):
        U=Es[k]
        t=h1//4; leg=h1%4
        tens[t]=apply_u(tens[t],U,leg)
    S=contract_t(tens,bonds,phys,log)
    if Ulog is not None:
        S=S.reshape(1024,64)@Ulog.transpose(0,1)
        S=S.reshape((4,)*8)
    return S

def unitary_from_params(H):
    return torch.linalg.matrix_exp(1j*(H+H.conj().transpose(0,1)))
