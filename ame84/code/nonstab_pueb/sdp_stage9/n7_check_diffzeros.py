"""Compute the difference-weight pure-zero orbit coefficients of the R1 point.

For the cheap forbidden orbits with one non-diagonal local type t and six
identity types 0 (multiset {t,0^6}, 7 arrangements), compute
   E_o = sum_{distinct perms} (x) L_t   (the orbit-sum element)
   c_o = <E_o, X'> / |orbit|
from the saved R1 point X' = d_rho Gamma_rho.  In the true relaxation
condition A requires c_o = 0 for every such orbit (difference weight 1).
Exact trace check: sum_rho d_rho Tr(E_o,rho) = Tr(E_o) = 0 for these orbits.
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
def unflat(x): return [x[offsets[i]:offsets[i+1]].reshape(mvals[i],mvals[i]) for i in range(n)]
x=np.load('n7_pocs_purezero_solution.npy'); X=unflat(x)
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
osz=np.array([len(o) for o in lorbits])
t0_=ltype[((0,0),(0,0))]
diag_orbit_types=[ltype[((v,v))] for v in [(0,0),(2,0),(1,0)]]
nondiag=[t for t in range(16) if t not in diag_orbit_types]
print('diagonal type ids',diag_orbit_types,'non-diagonal count',len(nondiag),flush=True)
def lblock(alpha,coef):
    if alpha==0: return np.tensordot(coef,B0,axes=(0,0))
    if alpha==1: return np.tensordot(coef,B1,axes=(0,0))
    return np.array([[np.dot(coef,lam[alpha-2])]],dtype=complex)
cache={}
def compress(alpha,part,type_ids):
    key=(alpha,part,type_ids)
    v=cache.get(key)
    if v is not None: return v
    Q=Qs[(alpha,part)]; c=len(type_ids); n_=nn[alpha]; m=Q.shape[1]
    if c==0: res=np.ones((1,1),dtype=complex)
    else:
        T=Q.reshape((n_,)*c+(m,)); T=np.ascontiguousarray(T)
        for s in range(c):
            R=lblock(alpha,np.eye(16)[type_ids[s]])
            T=np.tensordot(R,T,axes=([1],[s])); T=np.moveaxis(T,0,s)
        T=np.ascontiguousarray(T).reshape((n_**c,m))
        res=Q.conj().T@T
    cache[key]=res
    return res
def orbit_blocks(types):
    # E_o = sum over distinct perms of (x) L_t, types a list of 7 type ids
    perms=sorted(set(itertools.permutations(types)))
    acc=[np.zeros((mvals[i],mvals[i]),dtype=complex) for i in range(n)]
    for perm in perms:
        for bi,(sites_by_class,parts,mval,dval) in enumerate(binfo):
            Y=None
            for a in range(5):
                sites=sites_by_class[a]
                if not sites: continue
                tids=tuple(perm[s] for s in sites)
                Xa=compress(a,parts[a],tids)
                Y=Xa if Y is None else np.kron(Y,Xa)
            acc[bi]+=Y
    return acc
def orbit_size(mult):
    cnt=Counter(mult); p=factorial(n_total)
    for c in cnt.values(): p//=factorial(c)
    for t in mult: p*=osz[t]
    return p
def coeff(mult,tag):
    Eo=orbit_blocks(list(mult))
    tr=sum(dvals[i]*np.trace(Eo[i]).real for i in range(n))
    coef=sum(np.trace(Eo[i].conj().T@X[i]) for i in range(n))/orbit_size(mult)
    print('%s: Tr(E_o)=%.2e  c_o=%.6e  t=%.0f'%(tag,tr,coef.real,time.time()-t0),flush=True)
    return coef
# controls: Gamma_00 (should be 1) and the all-h / all-p diagonal orbitals
print('--- controls ---',flush=True)
c00=coeff((t0_,)*n_total,'{0^7}')
ch=coeff((13,)*n_total,'{13^7}')
cp=coeff((4,)*n_total,'{4^7}')
print('--- genuine difference-weight-1 orbits {t,d^6} (letters weight >=6) ---',flush=True)
vals=[]
for d in (13,4):
    for t in nondiag:
        c=coeff((t,)+(d,)*(n_total-1),'{%d,%d^6}'%(t,d))
        vals.append(abs(c))
print('max |c_o| over genuine weight-1 orbits: %.3e'%max(vals))
print('controls: |c00|=%.3e |c_h|=%.3e |c_p|=%.3e'%(abs(c00),abs(ch),abs(cp)))
print('saved; t=%.0f'%(time.time()-t0))
