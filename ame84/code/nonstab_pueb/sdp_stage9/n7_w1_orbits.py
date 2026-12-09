"""Blocks of all 364 difference-weight-1 pure-zero orbits (condition A).

A weight-1 orbit has one non-diagonal local pair type t (13 choices) and six
diagonal types from {0 (z/z), 13 (h/h), 4 (p/p)}: 13*C(8,6)=364 orbits.
Element E_o = sum over distinct permutations of (x) L_t.  The blocks are
computed by the validated product formula; exact check: sum_rho d_rho
Tr(E_{o,rho}) = Tr(E_o) = 0 (no diagonal pairs in these orbits).
Saved: H[o] = flat(conj(E_o)) of length 170544 (the constraint functional
<h_o, X'> = Tr(E_o^dag X) = 0).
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
offsets=np.zeros(n+1,dtype=np.int64)
for i in range(n): offsets[i+1]=offsets[i]+mvals[i]*mvals[i]
N=int(offsets[-1])
def flat(bl): return np.concatenate([bl[i].ravel() for i in range(n)])
# local data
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
t0_=ltype[((0,0),(0,0))]
diag=[t0_, ltype[((2,0),(2,0))], ltype[((1,0),(1,0))]]
nondiag=[t for t in range(16) if t not in diag]
print('diag types',diag,'nondiag',nondiag,flush=True)
def lblock(alpha,tid):
    coef=np.eye(16)[tid]
    if alpha==0: return np.tensordot(coef,B0,axes=(0,0))
    if alpha==1: return np.tensordot(coef,B1,axes=(0,0))
    return np.array([[np.dot(coef,lam[alpha-2])]],dtype=complex)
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
# diagonal multisets of size 6 over the three diagonal types
diag_mults=[]
for m0 in range(7):
    for m13 in range(7-m0):
        m4=6-m0-m13
        diag_mults.append((m0,m13,m4))
print('diag multisets',len(diag_mults),flush=True)
orbits=[]
for t in nondiag:
    for (m0,m13,m4) in diag_mults:
        types=[t]+[t0_]*m0+[diag[1]]*m13+[diag[2]]*m4
        orbits.append((t,m0,m13,m4,tuple(sorted(types))))
print('orbits',len(orbits),flush=True)
H=np.zeros((len(orbits),N),dtype=complex)
cache={}
for oi,(t,m0,m13,m4,types) in enumerate(orbits):
    if oi>0 and orbits[oi][0]!=orbits[oi-1][0]:
        cache.clear()
    Eo=orbit_blocks(list(types))
    tr=sum(dvals[i]*np.trace(Eo[i]).real for i in range(n))
    H[oi]=flat([Eo[i].conj() for i in range(n)])
    tag='t=%2d diag=(%d,%d,%d)'%(t,m0,m13,m4)
    print('%3d/%d %s Tr=%.2e cache=%d t=%.0f'%(oi+1,len(orbits),tag,tr,len(cache),time.time()-t0),flush=True)
np.save('n7_w1_orbits.npy',H)
with open('n7_w1_orbits_meta.pkl','wb') as f: pickle.dump(orbits,f)
print('saved n7_w1_orbits.npy shape',H.shape,'t=%.0f'%(time.time()-t0))
