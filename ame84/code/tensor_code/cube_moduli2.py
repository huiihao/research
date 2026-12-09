import numpy as np, sys, time
from itertools import combinations
sys.path.insert(0,'D:/lefttosolve/agents/tensor_code')
import ame44manifold as AM

v0=AM.ame44_mds(); N=256
# moduli basis
J=AM.jacobian(v0)
U,s,Vt=np.linalg.svd(J,full_matrices=True)
rank=int((s>1e-8*s[0]).sum())
null=Vt[rank:].T
gaug=[]; anti=[]
for a in range(4):
    for b in range(a+1,4):
        A=np.zeros((4,4),dtype=complex); A[a,b]=1; A[b,a]=-1; anti.append(A)
        B=np.zeros((4,4),dtype=complex); B[a,b]=1j; B[b,a]=1j; anti.append(B)
for a in range(4):
    A=np.zeros((4,4),dtype=complex); A[a,a]=1j; anti.append(A)
for leg in range(4):
    for A in anti:
        T=np.tensordot(A,v0.reshape((4,)*4),axes=([1],[leg])); T=np.moveaxis(T,0,leg).reshape(-1)
        g=np.zeros(2*N); g[0::2]=T.real; g[1::2]=T.imag
        gaug.append(g)
G=np.array(gaug).T
Qg,_=np.linalg.qr(G); P=np.eye(2*N)-Qg@Qg.T
nullP=P@null
Ub,sb,Vtb=np.linalg.svd(nullP,full_matrices=False)
MOD=Ub[:,:15]
print('moduli basis 15, checks:',np.abs(J@MOD).max(),sb[14],sb[15])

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
    args=[tensors[v].reshape((4,)*4) for v in range(8)]
    T=np.einsum(eq,*args,optimize='greedy')
    n=np.linalg.norm(T)
    return T/n if n>1e-13 else None

def sample_mod(rng,eps):
    c=rng.normal(size=15)
    d=MOD@c
    v=v0+eps*(d[0::2]+1j*d[1::2]); v/=np.linalg.norm(v)
    v,f=AM.newton_project(v,iters=10,tol=1e-13)
    v/=np.linalg.norm(v)
    return v,np.abs(f).max()

if __name__=='__main__':
    eps=float(sys.argv[1]) if len(sys.argv)>1 else 0.3
    ntrial=int(sys.argv[2]) if len(sys.argv)>2 else 3
    for trial in range(ntrial):
        rng=np.random.default_rng(77+trial)
        tensors=[]; fmax=0
        for v in range(8):
            st,f=sample_mod(rng,eps); fmax=max(fmax,f); tensors.append(st)
        T=build_cube(tensors); l,d=ame_loss(T)
        good=sum(1 for x in d if x<1e-9)
        ds=sorted(((x,subs[i]) for i,x in enumerate(d)),reverse=True)
        print('eps %.2f trial %d AMEdev %.2e cube loss %.6f (x256 %.3f) good %d'%(eps,trial,fmax,l,l*256,good),flush=True)
        print('   worst:',[(s,'%.3f'%(x*256)) for x,s in ds[:8]],flush=True)
