import numpy as np, itertools
from itertools import combinations

def gadd(a,b): return a^b
mul=[[0]*4 for _ in range(4)]; log={1:0,2:1,3:2}; pw={0:1,1:2,2:3}
for a in range(4):
    for b in range(4):
        mul[a][b]=0 if (a==0 or b==0) else pw[(log[a]+log[b])%3]
def ame44():
    psi=np.zeros((4,)*4,dtype=complex)
    for x in range(4):
        for y in range(4):
            psi[x,y,gadd(x,y),gadd(x,mul[2][y])]=0.25
    return psi
PSI=ame44()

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

# cube Q3: vertices 0..7, directions 0,1,2 (bits)
edges=[]
for v in range(8):
    for d in range(3):
        w=v^(1<<d)
        if v<w: edges.append((v,w,d))
# leg assignment: each vertex tensor has legs (boundary, dir0, dir1, dir2) as a permutation of 0..3
def build(perm, orient=None):
    # perm: tuple of 4 leg-slots assigned to (boundary, d0, d1, d2)
    # tensor index: order legs as perm[0],perm[1],perm[2],perm[3] -> use np.transpose(PSI,perm)
    T0=np.transpose(PSI,perm)
    # labels: boundary leg of v -> 'p{v}'; dir d bond at v -> 'b{d}_{min}' unique per edge
    labels=[]
    letters=[chr(ord('a')+i) for i in range(26)]
    out=[]
    for v in range(8):
        # T0 legs in order (boundary,d0,d1,d2)
        lab=[]
        lab.append('P'+str(v))
        for d in range(3):
            w=v^(1<<d)
            e=(min(v,w),max(v,w))
            lab.append('E%d_%d'%(e[0],e[1]))
        labels.append(lab)
    # einsum
    args=[T0]*8
    all_labels={}
    cnt=0
    def ren(l):
        nonlocal cnt
        if l not in all_labels:
            all_labels[l]=chr(ord('A')+cnt); cnt+=1
        return all_labels[l]
    ss=[ ''.join(ren(labels[v][i]) for i in range(4)) for v in range(8)]
    out_s=''.join(ren('P'+str(v)) for v in range(8))
    eq=','.join(ss)+'->'+out_s
    T=np.einsum(eq,*args,optimize='greedy')
    nrm=np.linalg.norm(T)
    if nrm<1e-13: return None
    return T/nrm

best=(1e9,None)
for perm in itertools.permutations(range(4)):
    T=build(perm)
    if T is None: continue
    l,d=ame_loss(T)
    if l<best[0]: best=(l,perm,T)
    print('perm',perm,'loss %.6f (x256 %.3f)'%(l,l*256),'good',sum(1 for x in d if x<1e-9),flush=True)
print('BEST',best[0],best[1])
np.save('D:/lefttosolve/agents/tensor_code/cube_best.npy',best[2].reshape(-1))
