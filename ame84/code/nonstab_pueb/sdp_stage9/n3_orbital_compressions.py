"""Compute the 816 n=3 orbital compressions C_j = Q^dag E_j Q for Q72 and Q36.

Orbital key = sorted triple of local pair-orbit types; the pairs (A,B) run over
[16]^3 x [16]^3.  For each key, C_j = sum_{(A,B) in orbit} q_A q_B^dag
(row-gather form, no 4096x4096 orbital matrices).
"""
import numpy as np, itertools, time
t0=time.time()
d=np.load('n3_isotypic_bases.npz'); Q72=d['Q72']; Q36=d['Q36']
keys=list(itertools.combinations_with_replacement(range(16),3))
keyid={k:i for i,k in enumerate(keys)}
# letters: 16^3 tuples of local 16-labels; lab[L,s]
lab=np.array(list(itertools.product(range(16),repeat=3)),dtype=np.int16)
# local pair-type table ltype_table[a,b]
def det(A): return (A[0][0]*A[1][1]-A[0][1]*A[1][0])%4
def mm(A,B): return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(2))%4 for j in range(2)) for i in range(2))
Jm=((0,1),(3,0))
def is_sp(A):
    AT=tuple(zip(*A)); return mm(mm(AT,Jm),A)==tuple(tuple(x%4 for x in r) for r in Jm)
labels=[(a,b) for a in range(4) for b in range(4)]
Sp=[A for A in [((a,b),(c,d)) for a,b,c,d in itertools.product(range(4),repeat=4)] if det(A)%2==1 and is_sp(A)]
def act(A,v): return ((A[0][0]*v[0]+A[0][1]*v[1])%4,(A[1][0]*v[0]+A[1][1]*v[1])%4)
seen=set(); lorbits=[]
for a in labels:
    for b in labels:
        if (a,b) in seen: continue
        o=set((act(S,a),act(S,b)) for S in Sp); seen|=o; lorbits.append(sorted(o))
ltype={}
for t,o in enumerate(lorbits):
    for p in o: ltype[p]=t
ltype_table=np.array([[ltype[(labels[a],labels[b])] for b in range(16)] for a in range(16)],dtype=np.int16)
# key id matrix (4096 x 4096)
N=4096
enc=np.zeros((N,N),dtype=np.int32)
P=[]
for s in range(3):
    Ps=ltype_table[lab[:,s][:,None],lab[:,s][None,:]]
    P.append(Ps)
S=np.sort(np.stack(P,axis=0),axis=0)  # (3,N,N) sorted per pair
keycode=S[0].astype(np.int32)*256+S[1].astype(np.int32)*16+S[2].astype(np.int32)
lut=np.full(4096,-1,dtype=np.int32)
for i,k in enumerate(keys): lut[k[0]*256+k[1]*16+k[2]]=i
ids=lut[keycode]
print('key id range',ids.min(),ids.max(),'unique',len(np.unique(ids)),flush=True)
del P,S,keycode
C72=np.zeros((len(keys),72,72),dtype=complex)
C36=np.zeros((len(keys),36,36),dtype=complex)
flat=ids.ravel()
order=np.argsort(flat,kind='stable')
sorted_flat=flat[order]
bounds=np.searchsorted(sorted_flat,np.arange(len(keys)+1))
CH=100000
for i,k in enumerate(keys):
    idx=order[bounds[i]:bounds[i+1]]
    if len(idx)==0: continue
    for st in range(0,len(idx),CH):
        sub=idx[st:st+CH]; A=sub//N; B=sub%N
        C72[i]+=Q72[A].conj().T@Q72[B]
        C36[i]+=Q36[A].conj().T@Q36[B]
    if i%100==0: print('key',i,'size',len(idx),'t',round(time.time()-t0,1),flush=True)
np.savez('n3_orbital_compressions.npz',C72=C72,C36=C36,keys=np.array(keys))
print('saved n3_orbital_compressions.npz; total time',round(time.time()-t0,1))
