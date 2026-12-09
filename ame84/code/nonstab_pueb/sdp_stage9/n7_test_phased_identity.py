"""Test the phased identity  Gamma_{A,A-B} = i^{<A,B>} Gamma_{A,B}
at the W1 feasible point, for cheap orbits with nonzero total symplectic
product (where the phase is nontrivial and the identity is NOT the commuting
Eq. 65).

Orbit o = {10,1,1,1,13,13,13}: four mismatch sites of local types 10 (sym 1)
and 1,1,1 (sym 0), three diagonal h/h sites.  Total sym = 1, so sigma = i.
Partner orbit f(o) has local types (v10,v10-w10), (v1,v1-w1)^3, (h,0)^3.
"""
import numpy as np, itertools, time
from collections import Counter
t0=time.time()
import pickle
with open('n7_setup.pkl','rb') as f: S=pickle.load(f)
blocks=S['blocks']; binfo=S['binfo']; Qs=S['Qs']; nn=S['nn']; n_total=S['n_total']
dloc=np.load('n4_local.npz')
B0=dloc['B0']; B1=dloc['B1']; lam=dloc['lam']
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
# choose t=10 representative
v10,w10=lorbits[10][0]
v1,w1=lorbits[1][0]
h=(2,0); z=(0,0)
t2=ltype[(v10,((v10[0]-w10[0])%4,(v10[1]-w10[1])%4))]
u2=ltype[(v1,((v1[0]-w1[0])%4,(v1[1]-w1[1])%4))]
d1=ltype[(h,z)]
print('t=10 rep',v10,w10,'sym',sym(v10,w10),'-> type',t2)
print('t=1 rep',v1,w1,'sym',sym(v1,w1),'-> type',u2)
print('(h,0) type',d1,flush=True)
o_types=(10,1,1,1,13,13,13)
f_types=(t2,u2,u2,u2,d1,d1,d1)
o2_types=(10,10,1,1,13,13,13)
f2_types=(t2,t2,u2,u2,d1,d1,d1)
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
def orbit_size(mult):
    cnt=Counter(mult); p=1
    for c in cnt.values(): p*=1
    from math import factorial
    p=factorial(n_total)
    for c in cnt.values(): p//=factorial(c)
    for t in mult: p*=len(lorbits[t])
    return p
x=np.load('n7_w1_gram_solution.npy')
def coeff(types):
    Eo=orbit_blocks(list(types)); h=flat([Eo[i].conj() for i in range(n)])
    return np.vdot(h,x)/orbit_size(types)
for tag,ot,ft,sig in (('pair1 (sym 1)',o_types,f_types,1j),('pair2 (sym 2)',o2_types,f2_types,-1.0)):
    co=coeff(ot); cf=coeff(ft)
    print('%s: c_o=%.6e c_f=%.6e  |c_f - sigma*c_o|=%.3e  |c_o|=%.3e |c_f|=%.3e'%(
        tag,co.real,cf.real,abs(cf-sig*co),abs(co),abs(cf)),flush=True)
print('done t=%.0f'%(time.time()-t0))
