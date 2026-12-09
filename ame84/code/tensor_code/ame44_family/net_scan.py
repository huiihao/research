import numpy as np, time, sys
from itertools import combinations
import torch
try: torch.set_num_threads(2)
except Exception: pass
import p16_family as F

psiO=np.load('D:/lefttosolve/agents/tensor_code/O16_state.npy').reshape((4,)*4)
GEN=[np.load('D:/lefttosolve/oma-research/ame44_gen_s%d.npy'%k).reshape((4,)*4)/4.0 for k in (0,1)]
letters='abcdefghijklmnopqrstuvwxyz'
def _reduce_repeats(T,labels):
    labels=list(labels); T=np.asarray(T)
    from collections import Counter
    while True:
        c=Counter(labels); reps=[l for l,n in c.items() if n>=2]
        if not reps: return T,labels
        lab=reps[0]
        pos=[k for k,l in enumerate(labels) if l==lab][:2]
        perm=pos+[k for k in range(len(labels)) if k not in pos]
        Tp=np.transpose(T,perm); d=Tp.shape[0]
        Tp=Tp.reshape(d,d,-1)
        Td=np.zeros(Tp.shape[2],dtype=Tp.dtype)
        for a in range(d): Td+=Tp[a,a,:]
        T=Td.reshape(Tp.shape[2:])
        labels=[l for k,l in enumerate(labels) if k not in pos]
def _reduce_repeats(T,labels):
    labels=list(labels); T=np.asarray(T)
    from collections import Counter
    while True:
        c=Counter(labels); reps=[l for l,n in c.items() if n>=2]
        if not reps: return T,labels
        lab=reps[0]
        pos=[k for k,l in enumerate(labels) if l==lab][:2]
        perm=pos+[k for k in range(len(labels)) if k not in pos]
        Tp=np.transpose(T,perm); rest=Tp.shape[2:]; d=Tp.shape[0]
        Tp=Tp.reshape(d,d,-1)
        Td=np.zeros(Tp.shape[2],dtype=Tp.dtype)
        for a in range(d): Td+=Tp[a,a,:]
        T=Td.reshape(rest)
        labels=[l for k,l in enumerate(labels) if k not in pos]
def contract(tensors,bonds,phys,log):
    Tn=len(tensors)
    labs=[[('h',t*4+l) for l in range(4)] for t in range(Tn)]
    for k,(h1,h2) in enumerate(bonds):
        for t in range(Tn):
            for l in range(4):
                h=t*4+l
                if h==h1 or h==h2: labs[t][l]=('b',k)
    tens=[np.asarray(t) for t in tensors]
    for t in range(Tn): tens[t],labs[t]=_reduce_repeats(tens[t],labs[t])
    while len(tens)>1:
        best=None
        for i in range(len(tens)):
            for j in range(i+1,len(tens)):
                shared=[l for l in labs[i] if l in labs[j]]
                if not shared: continue
                out=[l for l in labs[i] if l not in shared]+[l for l in labs[j] if l not in shared]
                sz=4**len(out)
                if best is None or sz<best[0]: best=(sz,i,j,shared,out)
        if best is None: raise RuntimeError('disconnected network')
        _,i,j,shared,out=best
        ai=[labs[i].index(l) for l in shared]; aj=[labs[j].index(l) for l in shared]
        T=np.tensordot(tens[i],tens[j],axes=(ai,aj))
        newlab=[l for l in labs[i] if l not in shared]+[l for l in labs[j] if l not in shared]
        tens=[t for k,t in enumerate(tens) if k not in (i,j)]+[T]
        labs=[l for k,l in enumerate(labs) if k not in (i,j)]+[newlab]
    lab=labs[0]; ext=list(phys)+list(log); want=[('h',h) for h in ext]
    perm=[lab.index(w) for w in want]
    return np.transpose(tens[0],perm)
def ranks5(S):
    ranks=[]
    for A in combinations(range(5),4):
        setA=list(A); setB=[i for i in range(5) if i not in A]
        perm=setA+setB+[5,6,7]
        M=S.transpose(perm).reshape(256,256)
        if np.iscomplexobj(M):
            sv=torch.linalg.svdvals(torch.tensor(M,dtype=torch.complex128)).cpu().numpy()
        else:
            sv=np.linalg.svd(M,compute_uv=False)
        ranks.append(int((sv>1e-8).sum()))
    return ranks
_subcache=[]
for W in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(W))) in _subcache: continue
    _subcache.append(tuple(sorted(W)))
def devs35(S):
    I=np.eye(256)/256; out=[]
    for W in _subcache:
        comp=[k for k in range(8) if k not in W]
        M=S.transpose(list(W)+comp).reshape(256,256); rho=M@M.conj().T
        out.append(float(np.linalg.norm(rho-I)**2))
    return np.array(out)
def gen_topology(T,rng):
    allhalf=list(range(4*T))
    ext=rng.choice(allhalf,8,replace=False).tolist()
    internal=[h for h in allhalf if h not in ext]
    rng.shuffle(internal)
    bonds=[(internal[2*k],internal[2*k+1]) for k in range(len(internal)//2)]
    return bonds,ext[:5],ext[5:]
def vertex_tensors(T,mode,rng,entry=(0,0)):
    if mode=='O16': return [psiO for _ in range(T)]
    if mode=='gen0': return [GEN[0] for _ in range(T)]
    if mode=='gen1': return [GEN[1] for _ in range(T)]
    if mode=='genmix': return [GEN[int(rng.integers(2))] for _ in range(T)]
    if mode=='enph1':
        return [F.enphased({entry:rng.uniform(0,2*np.pi)}) for _ in range(T)]
    if mode=='enph16':
        nz=[(a,b) for a in range(16) for b in range(16) if F.build_P()[a,b]!=0]
        return [F.enphased({e:rng.uniform(0,2*np.pi) for e in nz}) for _ in range(T)]
    if mode=='enph_multi':
        # k random entries per vertex with random phases
        nz=[(a,b) for a in range(16) for b in range(16) if F.build_P()[a,b]!=0]
        out=[]
        for _ in range(T):
            es=rng.choice(len(nz),size=4,replace=False)
            out.append(F.enphased({nz[e]:rng.uniform(0,2*np.pi) for e in es}))
        return out
    raise ValueError(mode)
def scan(T,N,mode='O16',seed=0,report_every=1):
    rng=np.random.default_rng(seed)
    rng_ph=np.random.default_rng(seed+1000003)
    t0=time.time(); passers=0; best=(1e9,None,None); results=[]
    for trial in range(N):
        bonds,phys,log=gen_topology(T,rng)
        tens=vertex_tensors(T,mode,rng_ph)
        try:
            S=contract(tens,bonds,phys,log)
        except RuntimeError:
            continue
        nrm=np.linalg.norm(S)
        if nrm<1e-10: continue
        S=S/nrm
        r=ranks5(S)
        if min(r)>=256:
            passers+=1
            d=devs35(S); tot=float(d.sum())
            results.append((tot,trial,int((d<1e-9).sum()),float(d.max())))
            if tot<best[0]: best=(tot,trial,d)
            if report_every and passers<=20:
                print('PASS trial',trial,'tot',tot,tot*256,'good',int((d<1e-9).sum()),'max',float(d.max()),flush=True)
    results.sort()
    print(f'DONE T={T} mode={mode} N={N} passers={passers} best={best[0]} ({best[0]*256 if best[0]<1e8 else -1:.3f}/256) t={time.time()-t0:.1f}s',flush=True)
    for r in results[:5]: print('   top',r[1],'tot',r[0]*256,'good',r[2],'max',r[3],flush=True)
    return best,results,passers
if __name__=='__main__':
    T=int(sys.argv[1]); N=int(sys.argv[2]); mode=sys.argv[3] if len(sys.argv)>3 else 'O16'; seed=int(sys.argv[4]) if len(sys.argv)>4 else 0
    scan(T,N,mode,seed)
