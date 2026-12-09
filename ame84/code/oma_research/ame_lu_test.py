import torch, numpy as np, time
torch.set_default_dtype(torch.float64)
import ame_fullopt as A
# code 7 from the signature scan
vs=[(345,1021),(438,410),(603,416),(779,489)]
def pc(x): return bin(x).count('1')
def apply_pauli_np(v,x,z):
    idx=np.arange(1024)
    ph=(1j)**(pc(x&z))
    sign=np.array([(-1)**(pc(z & (b^x))) for b in range(1024)])
    return ph*sign*v[idx^x]
def projector(vs):
    P=np.zeros((1024,1024),dtype=complex)
    for a in range(1024):
        v=np.zeros(1024,dtype=complex); v[a]=1.0
        for (x,z) in vs: v=0.5*(v+apply_pauli_np(v,x,z))
        P[:,a]=v
    return P
P2=projector(vs)
T=np.array(A.build_near(),dtype=np.complex128).reshape((4,)*8)
Mn=T.reshape(1024,64); P1=64.0*(Mn@Mn.conj().T)
print('P1/P2 rank',int((np.linalg.eigvalsh(P1)>0.5).sum()),int((np.linalg.eigvalsh(P2)>0.5).sum()))
def apply_LU(P,Us):
    # P 1024x1024, parties 0..4 (ququarts); apply Us[p] on party p to both sides
    T=torch.tensor(P,dtype=torch.complex128).reshape((4,)*5+(4,)*5)
    perm=list(range(10))
    # move each party's bra and ket axes to front group
    for p in range(5):
        pass
    # simpler: reshape to (4,)*10 and apply U on axis p and 5+p via einsum
    X=T
    for p in range(5):
        U=Us[p]
        X=torch.einsum('ab,...b...->...a...',U,X) if False else X
    return X
# implement LU via sequential axis application
def apply_axis(U,X,axis):
    # X shape (4,)*10; apply U to axis
    perm=[axis]+[k for k in range(10) if k!=axis]
    inv=np.argsort(perm)
    Y=X.permute(*perm).reshape(4,-1)
    Y=U@Y
    return Y.reshape((4,)*10).permute(*inv)
def fid(Us):
    X=torch.tensor(P1,dtype=torch.complex128).reshape((4,)*10)
    for p in range(5): X=apply_axis(Us[p],X,p)
    Y=torch.tensor(P2,dtype=torch.complex128).reshape((4,)*10)
    # F = Tr(X Y)/64 ; X=(LU)P1(LU)^dag; Y=P2
    tr=(X.conj()*Y).sum()/64.0
    return tr.real
if __name__=='__main__':
    ents=[torch.randn(4,4,dtype=torch.complex128,requires_grad=True) for _ in range(5)]
    opt=torch.optim.Adam(ents,lr=0.02)
    best=-1
    for it in range(300):
        opt.zero_grad()
        Us=[torch.matrix_exp(1j*(e+e.conj().transpose(0,1))) for e in ents]
        F=fid(Us)
        (-F).backward(); opt.step()
        v=float(F.detach()); best=max(best,v)
        if it%50==0: print('it',it,'fid',v,flush=True)
    print('BEST FID',best,flush=True)
