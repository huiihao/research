import torch, numpy as np, time, sys, itertools
from itertools import combinations
torch.set_default_dtype(torch.float64)
rng=np.random.default_rng(0)
allhalf=list(range(24))
def reproduce(target):
    r=np.random.default_rng(0)
    for trial in range(target+1):
        ext=r.choice(allhalf,8,replace=False).tolist()
        internal=[h for h in allhalf if h not in ext]; r.shuffle(internal)
        bonds=[(internal[2*k],internal[2*k+1]) for k in range(len(internal)//2)]
        phys=ext[:5]; log=ext[5:]
    return ext,bonds,phys,log
psiO=np.load('D:/lefttosolve/agents/tensor_code/O16_state.npy').reshape((4,)*4)
letters='abcdefghijklmnopqrstuvwx'
I=torch.eye(256,dtype=torch.complex128)/256
subs=[]
for W in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(W))) in subs: continue
    subs.append(tuple(sorted(W)))
def contract_network(tensors,labels):
    tensors=[t.clone() for t in tensors]; labels=[list(l) for l in labels]
    while len(tensors)>1:
        best=None
        for i in range(len(tensors)):
            for j in range(i+1,len(tensors)):
                li,lj=labels[i],labels[j]; shared=[l for l in li if l in lj]
                if not shared: continue
                out=[l for l in li if l not in shared]+[l for l in lj if l not in shared]
                sz=4**len(out)
                if best is None or sz<best[0]: best=(sz,i,j,shared,out)
        if best is None: raise RuntimeError('disconnected')
        _,i,j,shared,out=best
        sub=''.join(labels[i])+','+''.join(labels[j])+'->'+''.join(out)
        T=torch.einsum(sub,tensors[i],tensors[j])
        tensors=[t for k,t in enumerate(tensors) if k not in (i,j)]+[T]
        labels=[l for k,l in enumerate(labels) if k not in (i,j)]+[out]
    return tensors[0],labels[0]
def build_state(Us, Ulog=None, target=None):
    if target is None: target=TARGET
    ext,bonds,phys,log=reproduce(target)
    # labels
    label={}
    for k,h in enumerate(ext): label[h]=letters[k]
    for k,(h1,h2) in enumerate(bonds): label[h1]=letters[8+k]; label[h2]=letters[8+k]
    tensors=[]; labels=[]
    for t in range(6):
        legs=[label[t*4+l] for l in range(4)]
        tensors.append(torch.tensor(psiO,dtype=torch.complex128)); labels.append(legs)
    # process each bond by its label, using current tensor leg counts
    for bidx in range(len(bonds)):
        bL=letters[8+bidx]; U=Us[bidx]
        pos=[(t,labels[t].index(bL)) for t in range(len(tensors)) if bL in labels[t]]
        if len(pos)!=2: raise RuntimeError(f'bond label {bL} found {len(pos)} times')
        (t1,p1),(t2,p2)=pos
        if t1==t2:
            T=tensors[t1]; nd=T.dim()
            pp=sorted([p1,p2]); others=[k for k in range(nd) if k not in pp]
            Tp=T.permute(pp[0],pp[1],*others).reshape(4,4,-1)
            Tn=torch.einsum('ab,ab...->...',U,Tp)
            tensors[t1]=Tn.reshape((4,)*len(others))
            labels[t1]=[l for l in labels[t1] if l!=bL]
        else:
            t,p=t2, p2 if t2!=t1 else p1
            T=tensors[t]; nd=T.dim()
            perm=[p]+[k for k in range(nd) if k!=p]; inv=np.argsort(perm)
            Tp=T.permute(*perm).reshape(4,-1); Tp=U@Tp
            tensors[t]=Tp.reshape((4,)*nd).permute(*inv)
    S,outlabels=contract_network(tensors,labels)
    # reorder to output order ext = phys+log
    if outlabels!=letters[:8]:
        perm=[outlabels.index(letters[k]) for k in range(8)]
        S=S.permute(*perm)
    # apply logical U(64) on the last 3 legs
    if Ulog is not None:
        S=S.reshape(1024,64)@Ulog.transpose(0,1)
        S=S.reshape((4,)*8)
    return S
def loss35(S):
    S=S/S.norm()
    T=S.reshape((4,)*8); L=0.0; good=0; mx=0.0
    for W in subs:
        cc=[k for k in range(8) if k not in W]
        M=T.permute(*W,*cc).reshape(256,256); rho=M@M.conj().T
        d=((rho-I).abs()**2).sum(); L=L+d; mx=max(mx,float(d.detach())); good+=int(d<1e-9)
    return L,good,mx
TARGET=1735
if __name__=='__main__':
    import sys
    if len(sys.argv)>1: TARGET=int(sys.argv[1])
    # bare network check
    Us=[torch.eye(4,dtype=torch.complex128) for _ in range(8)]
    S=build_state(Us,None)
    L,good,mx=loss35(S)
    print('bare trial1735 total',float(L),float(L)*256,'good',good,'max',mx,flush=True)
    # optimize bond unitaries + logical U
    Us=[torch.zeros(4,4,dtype=torch.complex128,requires_grad=True) for _ in range(8)]
    Hl=torch.zeros(64,64,dtype=torch.complex128,requires_grad=True)
    params=Us+[Hl]
    opt=torch.optim.Adam(params,lr=0.02)
    best=1e9
    t0=time.time()
    for it in range(300):
        opt.zero_grad()
        Ubs=[torch.linalg.matrix_exp(1j*(e+e.conj().transpose(0,1))) for e in Us]
        Ulog=torch.linalg.matrix_exp(1j*(Hl+Hl.conj().transpose(0,1)))
        S=build_state(Ubs,Ulog)
        L,good,mx=loss35(S)
        L.backward(); opt.step()
        v=float(L.detach()); best=min(best,v)
        if it%50==0: print('it',it,'L',v,v*256,'good',good,'max',mx,'best',best*256,flush=True)
    print('DONE best',best,best*256,'t',time.time()-t0,flush=True)
