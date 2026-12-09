import numpy as np, sys
from itertools import combinations
sys.path.insert(0,'D:/lefttosolve/agents/tensor_code')
import ame44manifold as AM
v0=AM.ame44_mds(); MOD=np.load('D:/lefttosolve/agents/tensor_code/MOD15.npy')
subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
I=np.eye(256)/256
def ame_loss(T):
    s=T.reshape((4,)*8); loss=0.0; devs=[]
    for S in subs:
        comp=[i for i in range(8) if i not in S]
        T2=np.transpose(s,list(S)+comp).reshape(256,-1); rho=T2@T2.conj().T
        d=float(np.linalg.norm(rho-I)**2); loss+=d; devs.append(d)
    return loss,devs
def build_cube(tensors):
    labels=[]
    for v in range(8):
        lab=['P'+str(v)]
        for d in range(3):
            w=v^(1<<d); e=(min(v,w),max(v,w)); lab.append('E%d_%d'%e)
        labels.append(lab)
    all_labels={}; cnt=0
    def ren(l):
        nonlocal cnt
        if l not in all_labels:
            all_labels[l]=chr(ord('A')+cnt); cnt+=1
        return all_labels[l]
    ss=[''.join(ren(labels[v][i]) for i in range(4)) for v in range(8)]
    out_s=''.join(ren('P'+str(v)) for v in range(8))
    eq=','.join(ss)+'->'+out_s
    T=np.einsum(eq,*[tensors[v].reshape((4,)*4) for v in range(8)],optimize='greedy')
    n=np.linalg.norm(T)
    return T/n if n>1e-13 else None
def sample_mod(rng,eps):
    c=rng.normal(size=MOD.shape[1]); d=MOD@c
    v=v0+eps*(d[0::2]+1j*d[1::2]); v/=np.linalg.norm(v)
    v,f=AM.newton_project(v,iters=12,tol=1e-12)
    v/=np.linalg.norm(v)
    return v,np.abs(AM.constraints(v)).max()
if __name__=='__main__':
    epslist=[float(x) for x in sys.argv[1].split(',')] if len(sys.argv)>1 else [0.05]
    ntrial=int(sys.argv[2]) if len(sys.argv)>2 else 2
    for eps in epslist:
        for trial in range(ntrial):
            rng=np.random.default_rng(500+trial)
            tensors=[]; fmax=0
            for v in range(8):
                st,f=sample_mod(rng,eps); fmax=max(fmax,f); tensors.append(st)
            T=build_cube(tensors); l,d=ame_loss(T)
            good=sum(1 for x in d if x<1e-8)
            ds=sorted(((x,subs[i]) for i,x in enumerate(d)),reverse=True)
            print('eps %.3f tr %d AMEres %.1e cube loss %.6f (x256 %.3f) good %d worst %s'%(eps,trial,fmax,l,l*256,good,[(s,'%.2f'%(x*256)) for x,s in ds[:4]]),flush=True)
