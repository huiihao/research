import numpy as np, sys, time
from itertools import combinations
sys.path.insert(0,'D:/lefttosolve/agents/tensor_code')
import ame44manifold as AM
v0=AM.ame44_mds(); MOD=np.load('D:/lefttosolve/agents/tensor_code/MOD15.npy')
rng0=np.random.default_rng(2024)
POOL=[]
print('building pool...',flush=True)
for k in range(10):
    c=rng0.normal(size=15); d=MOD@c
    v=v0+0.1*(d[0::2]+1j*d[1::2]); v/=np.linalg.norm(v)
    v,f=AM.newton_project(v,iters=12,tol=1e-12); v/=np.linalg.norm(v)
    POOL.append(v); print('  state',k,'res',np.abs(AM.constraints(v)).max(),flush=True)
MDS=[v0 for _ in range(10)]
poolname=sys.argv[1] if len(sys.argv)>1 else 'mod'
pool=POOL if poolname=='mod' else MDS
subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
I=np.eye(256)/256
def loss(T):
    s=T.reshape((4,)*8); tot=0.0; devs=[]
    for S in subs:
        cc=[i for i in range(8) if i not in S]
        M=np.transpose(s,list(S)+cc).reshape(256,256); rho=M@M.conj().T
        d=float(np.linalg.norm(rho-I)**2); tot+=d; devs.append(d)
    return tot,devs
slots=[(v,l) for v in range(6) for l in range(4)]
letters=[chr(ord('A')+i) for i in range(20)]
rng=np.random.default_rng(7)
best=(9e9,None); valid=0; t0=time.time()
N=int(sys.argv[2]) if len(sys.argv)>2 else 120
for trial in range(N):
    perm=rng.permutation(24); phys=list(perm[:8]); rest=list(perm[8:])
    labels={}
    for k,slot in enumerate(phys): labels[slots[slot]]=letters[k]
    for b in range(8):
        a1,a2=rest[2*b],rest[2*b+1]
        labels[slots[a1]]=letters[8+b]; labels[slots[a2]]=letters[8+b]
    subs_str=[''.join(labels[(v,l)] for l in range(4)) for v in range(6)]
    out=''.join(letters[k] for k in range(8))
    eq=','.join(subs_str)+'->'+out
    try:
        tens=[pool[rng.integers(len(pool))].reshape((4,)*4) for _ in range(6)]
        st=np.einsum(eq,*tens,optimize='greedy')
    except Exception as e:
        continue
    st=np.asarray(st).reshape(-1); nrm=np.linalg.norm(st)
    if nrm<1e-13: continue
    valid+=1; st=st/nrm; l,devs=loss(st)
    if l<best[0]:
        best=(l,trial,subs_str); print('trial',trial,'new best %.6f (x256 %.3f) good %d t %.1f'%(l,l*256,sum(1 for x in devs if x<1e-9),time.time()-t0),flush=True)
    if l<1e-10:
        print('FOUND AME',trial,subs_str); break
print('DONE pool',poolname,'valid',valid,'best',best[0],'x256',best[0]*256 if best[0]<1e8 else None,'trial',best[1],flush=True)
if best[2]: print('best network',best[2],flush=True)
