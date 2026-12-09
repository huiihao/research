"""Blocks of the cheap difference-weight-2 pure-zero orbits.

Take the 48 NON-COMMUTING unordered pairs {u,v} of non-diagonal local types
(sym(u)+sym(v) != 0 mod 4) and the 9 diagonal multisets of size 5 with a
type repeated at least 4 times ({d^5}: 3, {d^4 d'}: 6).  That gives
48*9 = 432 orbits with only 21 or 42 arrangements each (15,120 total).
Their blocks are computed by the product formula; trace check:
sum_rho d_rho Tr E_{o,rho} = Tr E_o = 0 (no diagonal pairs).
Saved: n7_w2_cheap_orbits.npy (432 x 170544), flat(conj(E_o)).
"""
import numpy as np, itertools, time, pickle
from math import factorial
from collections import Counter
t0=time.time()
with open('n7_setup.pkl','rb') as f: S=pickle.load(f)
blocks=S['blocks']; binfo=S['binfo']; Qs=S['Qs']; nn=S['nn']; n_total=S['n_total']
dvals=np.array([b[3] for b in blocks])
dloc=np.load('n4_local.npz')
L=dloc['L']; B0=dloc['B0']; B1=dloc['B1']; lam=dloc['lam']
n=len(blocks); mvals=[b[2] for b in blocks]
off=np.zeros(n+1,dtype=np.int64)
for i in range(n): off[i+1]=off[i]+mvals[i]*mvals[i]
N=int(off[-1])
def flat(bl): return np.concatenate([b.ravel() for b in bl])
# local data (same construction as n7_w1_orbits.py)
def det(A): return (A[0][0]*A[1][1]-A[0][1]*A[1][0])%4
def mm(A,B): return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(2))%4 for j in range(2)) for i in range(2))
J=((0,1),(3,0))
def is_sp(A):
    AT=tuple(zip(*A)); return mm(mm(AT,J),A)==tuple(tuple(x%4 for x in r) for r in J)
labels=[(a,b) for a in range(4) for b in range(4)]
li={l:i for i,l in enumerate(labels)}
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
def sym(v,w): return (v[0]*w[1]-v[1]*w[0])%4
symtab={t:sym(lorbits[t][0][0],lorbits[t][0][1]) for t in range(16)}
t0_=ltype[((0,0),(0,0))]
diag=[t0_, ltype[((2,0),(2,0))], ltype[((1,0),(1,0))]]
nondiag=[t for t in range(16) if t not in diag]
print('symtab',symtab,'diag',diag,flush=True)
pairs=[]
for u in nondiag:
    for v in nondiag:
        if u<=v and (symtab[u]+symtab[v])%4!=0: pairs.append((u,v))
print('non-commuting u,v pairs:',len(pairs),flush=True)
diag_mults=[]
for i in range(3):
    m=[0,0,0]; m[i]=5; diag_mults.append(tuple(m))
for i in range(3):
    for j in range(3):
        if i!=j:
            m=[0,0,0]; m[i]=4; m[j]=1; diag_mults.append(tuple(m))
print('diagonal multisets:',diag_mults,flush=True)
orbits=[]
for (u,v) in pairs:
    for (m0,m13,m4) in diag_mults:
        types=[u,v]+[diag[0]]*m0+[diag[1]]*m13+[diag[2]]*m4
        a=factorial(7)
        for c in Counter(types).values(): a//=factorial(c)
        orbits.append(((u,v),(m0,m13,m4),tuple(types),a))
print('orbits',len(orbits),'total arrangements',sum(o[3] for o in orbits),flush=True)
def lblock(alpha,tid):
    coef=np.eye(16)[tid]
    if alpha==0: return np.tensordot(coef,B0,axes=(0,0))
    if alpha==1: return np.tensordot(coef,B1,axes=(0,0))
    return np.array([[np.dot(coef,lam[alpha-2])]],dtype=complex)
cache={}
def compress(alpha,part,tids):
    key=(alpha,part,tids)
    v=cache.get(key)
    if v is not None: return v
    Q=Qs[(alpha,part)]; c=len(tids); n_=nn[alpha]; m=Q.shape[1]
    if c==0: res=np.ones((1,1),dtype=complex)
    else:
        T=Q.reshape((n_,)*c+(m,)); T=np.ascontiguousarray(T)
        for s in range(c):
            R=lblock(alpha,tids[s])
            T=np.tensordot(R,T,axes=([1],[s])); T=np.moveaxis(T,0,s)
        T=np.ascontiguousarray(T).reshape((n_**c,m))
        res=Q.conj().T@T
    cache[key]=res
    return res
def orbit_blocks(types):
    perms=sorted(set(itertools.permutations(types)))
    acc=[np.zeros((mvals[i],mvals[i]),dtype=complex) for i in range(n)]
    for perm in perms:
        for bi,(sites_by_class,parts,mval,dval) in enumerate(binfo):
            Y=None
            for a in range(5):
                sites=sites_by_class[a]
                if not sites: continue
                Xa=compress(a,parts[a],tuple(perm[s] for s in sites))
                Y=Xa if Y is None else np.kron(Y,Xa)
            acc[bi]+=Y
    return acc
H=np.zeros((len(orbits),N),dtype=complex)
prev=None
for oi,(pr,dm,types,a) in enumerate(orbits):
    if pr!=prev:
        cache.clear(); prev=pr
        print('pair',pr,'t=%.0f'%(time.time()-t0),flush=True)
    Eo=orbit_blocks(list(types))
    tr=sum(dvals[i]*np.trace(Eo[i]).real for i in range(n))
    H[oi]=flat([Eo[i].conj() for i in range(n)])
    if oi%20==0:
        print('%3d/%d %s diag=%s arr=%d Tr=%.2e cache=%d t=%.0f'%(oi+1,len(orbits),str(pr),str(dm),a,tr,len(cache),time.time()-t0),flush=True)
np.save('n7_w2_cheap_orbits.npy',H)
np.save('n7_w2_cheap_meta.npy',np.array([(o[0][0],o[0][1],o[1][0],o[1][1],o[1][2],o[3]) for o in orbits]))
print('saved n7_w2_cheap_orbits.npy',H.shape,'t=%.0f'%(time.time()-t0))
