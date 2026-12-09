import numpy as np, time, sys
from itertools import combinations
rng=np.random.default_rng(0)
psiO=np.load('D:/lefttosolve/agents/tensor_code/O16_state.npy').reshape((4,)*4)
letters='abcdefghijklmnopqrstuvwxyz'
def contract(half,bonds,phys,log):
    # half: list of half-edge ids; ext sets; assign letters
    ext=list(phys)+list(log)
    letter_of={}
    for k,h in enumerate(ext): letter_of[h]=letters[k]
    for k,(h1,h2) in enumerate(bonds): letter_of[h1]=letters[len(ext)+k]; letter_of[h2]=letters[len(ext)+k]
    T=len(half)//4
    ops=[]; subs=[]
    for t in range(T):
        sub=''.join(letter_of[t*4+l] for l in range(4)); subs.append(sub); ops.append(psiO)
    out=''.join(letters[k] for k in range(8))
    S=np.einsum(','.join(subs)+'->'+out,*ops,optimize='greedy')
    return S
def ranks5(S,phys_idx):
    ranks=[]
    for A in combinations(range(5),4):
        setA=list(A); setB=[i for i in range(5) if i not in A]
        perm=setA+setB+[5,6,7]
        M=S.transpose(perm).reshape(256,256)
        sv=np.linalg.svd(M,compute_uv=False)
        ranks.append(int((sv>1e-8).sum()))
    return ranks
def devs35(S):
    I=np.eye(256)/256; out=[]; subs=[]
    for W in combinations(range(8),4):
        if tuple(sorted(set(range(8))-set(W))) in subs: continue
        subs.append(tuple(sorted(W)))
        comp=[k for k in range(8) if k not in W]
        M=S.transpose(list(W)+comp).reshape(256,256); rho=M@M.conj().T
        out.append(float(np.linalg.norm(rho-I)**2))
    return np.array(out)
T=int(sys.argv[2]) if len(sys.argv)>2 else 6
allhalf=list(range(4*T))
t0=time.time(); passers=0; best=(1e9,None); N=int(sys.argv[1]) if len(sys.argv)>1 else 200
for trial in range(N):
    ext=rng.choice(allhalf,8,replace=False).tolist()
    internal=[h for h in allhalf if h not in ext]
    rng.shuffle(internal)
    bonds=[(internal[2*k],internal[2*k+1]) for k in range(len(internal)//2)]
    phys=ext[:5]; log=ext[5:]
    S=contract(allhalf,bonds,phys,log)
    nrm=np.linalg.norm(S)
    if nrm<1e-10: continue
    S=S/nrm
    r=ranks5(S,[0,1,2,3,4])
    if min(r)>=256:
        passers+=1
        d=devs35(S); tot=d.sum()
        if tot<best[0]: best=(tot,trial,len(d[d<1e-9]),d.max(),d)
        print('PASS trial',trial,'total',tot,tot*256,'good',int((d<1e-9).sum()),'max',d.max(),flush=True)
print(f'done N={N} passers={passers} best={best[0]} good={best[2] if best[1] is not None else None} t={time.time()-t0:.1f}s',flush=True)
