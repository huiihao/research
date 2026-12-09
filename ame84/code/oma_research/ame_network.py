import numpy as np, random
from itertools import combinations
rng=np.random.default_rng(0)
def gadd(a,b): return a^b
mul=[[0]*4 for _ in range(4)]
log={1:0,2:1,3:2}; pw={0:1,1:2,2:3}
for a in range(4):
    for b in range(4):
        mul[a][b]=0 if (a==0 or b==0) else pw[(log[a]+log[b])%3]
psi=np.zeros((4,)*4,dtype=complex)
for x in range(4):
    for y in range(4):
        psi[x,y,gadd(x,y),gadd(x,mul[2][y])]=0.25
subsets=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subsets: subsets.append(S)
I=np.eye(256)/256

def ame_loss(state):
    s=state.reshape((4,)*8); loss=0.0
    for S in subsets:
        comp=[i for i in range(8) if i not in S]
        T2=s.transpose(list(S)+comp).reshape(256,-1)
        rho=T2@T2.conj().T
        loss+=np.linalg.norm(rho-I)**2
    return float(loss)

# leg slots: (vertex, leg) for 6 vertices x 4 legs = 24
slots=[(v,l) for v in range(6) for l in range(4)]
best=(1e9,None)
N=100
for trial in range(N):
    perm=rng.permutation(24)
    phys=list(perm[:8]); rest=list(perm[8:])
    # labels: physical labels 0..7, bond labels 8..15
    labels={}
    for k,slot in enumerate(phys): labels[slots[slot]]=str(k)
    for b in range(8):
        a1,a2=rest[2*b],rest[2*b+1]
        labels[slots[a1]]=str(8+b); labels[slots[a2]]=str(8+b)
    # build einsum
    args=[]; out=[]
    for v in range(6):
        args.append(psi); args.append(''.join(labels[(v,l)] for l in range(4)))
        # note: repeated labels within a tensor would be a trace; possible if two legs of same vertex paired
    out=''.join(str(k) for k in range(8))
    try:
        st=np.einsum(*args,out,optimize='greedy')
    except Exception as e:
        continue
    st=np.asarray(st).reshape(-1)
    nrm=np.linalg.norm(st)
    if nrm<1e-12: continue
    st=st/nrm
    l=ame_loss(st)
    if l<best[0]: best=(l,trial,phys,rest)
    if l<1e-9:
        print('FOUND',trial,l,flush=True); break
else:
    print('done, best',best[0],'trial',best[1],flush=True)
