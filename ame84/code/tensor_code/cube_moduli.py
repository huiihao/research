import numpy as np, itertools, sys
from itertools import combinations
sys.path.insert(0,'D:/lefttosolve/agents/tensor_code')
import ame44manifold as AM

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
    # tensors[v]: (4,)*4 with leg order (boundary, dir0, dir1, dir2)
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
    args=[tensors[v].reshape((4,)*4) for v in range(8)]
    T=np.einsum(eq,*args,optimize='greedy')
    n=np.linalg.norm(T)
    return T/n if n>1e-13 else None

if __name__=='__main__':
    v0=AM.ame44_mds()
    print('base constraints',np.abs(AM.constraints(v0)).max())
    mode=sys.argv[1] if len(sys.argv)>1 else 'base'
    nmax=int(sys.argv[2]) if len(sys.argv)>2 else 3
    eps=float(sys.argv[3]) if len(sys.argv)>3 else 0.3
    for trial in range(nmax):
        tensors=[]
        fmax=0
        for v in range(8):
            st,f=AM.sample_manifold(v0,eps,seed=1000*trial+v)
            fmax=max(fmax,np.abs(f).max())
            tensors.append(st)
        T=build_cube(tensors)
        l,d=ame_loss(T)
        good=sum(1 for x in d if x<1e-9)
        print('trial',trial,'tensor AME dev',fmax,'cube loss %.6f (x256 %.3f) good %d'%(l,l*256,good),flush=True)
        ds=sorted(((x,subs[i]) for i,x in enumerate(d)),reverse=True)
        print('   worst cuts:',[(s,'%.3f'%(x*256)) for x,s in ds[:6]],flush=True)
