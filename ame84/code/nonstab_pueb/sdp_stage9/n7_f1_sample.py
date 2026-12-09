"""Sample f1-constraint violations at the W1 feasible point.

For cheap allowed weight-4 orbits (four non-diagonal local types + three
h/h diagonal sites), compute c_o and c_{f1(o)} by the product formula and
report the relative violation |c_f - i^sym c_o| / max(|c_o|,|c_f|).
"""
import numpy as np, itertools, time
from collections import Counter
from math import factorial
import pickle
t0=time.time()
with open('n7_setup.pkl','rb') as f: S=pickle.load(f)
blocks=S['blocks']; binfo=S['binfo']; Qs=S['Qs']; nn=S['nn']; n_total=S['n_total']
dvals=np.array([b[3] for b in blocks])
dloc=np.load('n4_local.npz'); B0=dloc['B0']; B1=dloc['B1']; lam=dloc['lam']
n=len(blocks); mvals=[b[2] for b in blocks]
off=np.zeros(n+1,dtype=np.int64)
for i in range(n): off[i+1]=off[i]+mvals[i]*mvals[i]
N=int(off[-1])
def flat(bl): return np.concatenate([b.ravel() for b in bl])
# local type data
def det(A): return (A[0][0]*A[1][1]-A[0][1]*A[1][0])%4
def mm(A,B): return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(2))%4 for j in range(2)) for i in range(2))
J=((0,1),(3,0))
def is_sp(A):
    AT=tuple(zip(*A)); return mm(mm(AT,J),A)==tuple(tuple(x%4 for x in r) for r in J)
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
def sym(u,v): return (u[0]*v[1]-u[1]*v[0])%4
symtab=np.array([sym(*lorbits[t][0]) for t in range(16)])
f1tab=np.array([0,1,2,4,3,6,5,10,9,8,7,13,12,11,14,15])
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
            R=lblock(alpha,tids[s]); T=np.tensordot(R,T,axes=([1],[s])); T=np.moveaxis(T,0,s)
        T=np.ascontiguousarray(T).reshape((n_**c,m)); res=Q.conj().T@T
    cache[key]=res; return res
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
def orbit_size(mult):
    cnt=Counter(mult); p=factorial(n_total)
    for c in cnt.values(): p//=factorial(c)
    for t in mult: p*=len(lorbits[t])
    return p
x=np.load('n7_w1_gram_solution.npy')
d13=ltype[((2,0),(2,0))]
tests=[(10,10,10,10),(10,10,10,1),(10,10,1,1),(10,1,1,1),(7,7,7,7),(8,8,8,8),(9,9,9,9),(14,14,14,14)]
print('diag type',d13,flush=True)
for nd in tests:
    o=tuple(nd)+(d13,d13,d13)
    f=tuple(int(f1tab[t]) for t in o)
    so=int(symtab[list(o)].sum()%4)
    sig=1j**so
    Eo=orbit_blocks(list(o)); h=flat([Eo[i].conj() for i in range(n)]); co=np.vdot(h,x)/orbit_size(o)
    Ef=orbit_blocks(list(f)); hf=flat([Ef[i].conj() for i in range(n)]); cf=np.vdot(hf,x)/orbit_size(f)
    viol=abs(cf-sig*co)/max(abs(co),abs(cf),1e-30)
    print('nd=%s f=%s sym=%d |c_o|=%.3e |c_f|=%.3e rel viol=%.3e t=%.0f'%(
        str(nd),str(f),so,abs(co),abs(cf),viol,time.time()-t0),flush=True)
print('done t=%.0f'%(time.time()-t0))
