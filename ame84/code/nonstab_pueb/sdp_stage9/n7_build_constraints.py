"""n=7 constraint elements of the Gamma relaxation via the product formula.

For a letter orbit with representative a (vector types in {z,h,p} per site),
the group-averaged constraint element is
   (1/7!) sum_{pi in S_7} (x)_s M_{type_{pi(s)}}
with local A_1 elements
   M0(v) = avg_Sp |v><0|  = L_{type(v,0)}/|orbit|
   M2(v) = sum_b avg_Sp |v><b| = sum_t N_t(v)/|orbit_t| L_t
   D(v)  = avg_Sp |v><v|  = L_{type(v,v)}/|orbit|.
Blocks are computed with the Schur module bases of n7_setup.pkl.
Exact checks: the letter-space trace of the element equals
   Tr(A2_o)=1, Tr(D_o)=1, Tr(A1_o)=delta_{a,0}, Tr(C4)=16^7,
and the block trace  sum_rho d_rho Tr(X_rho)  must equal it.

Usage: python n7_build_constraints.py test | all
"""
import numpy as np, itertools, time, pickle, sys
from math import factorial
from collections import Counter
t0=time.time()
mode=sys.argv[1] if len(sys.argv)>1 else 'test'
dloc=np.load('n4_local.npz')
L=dloc['L']; B0=dloc['B0']; B1=dloc['B1']; lam=dloc['lam']
with open('n7_setup.pkl','rb') as f: S=pickle.load(f)
blocks=S['blocks']; binfo=S['binfo']; Qs=S['Qs']; nn=S['nn']; n_total=S['n_total']
dvals=np.array([b[3] for b in blocks])
# ---- local data ----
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
tp_loc=np.zeros((16,16),dtype=int)
for ia,la in enumerate(labels):
    for ib,lb in enumerate(labels): tp_loc[ia,ib]=ltype[(la,lb)]
vrep=[(0,0),(2,0),(1,0)]  # z,h,p
vsize=[1,3,12]
# local coefficient vectors per family and type
M0coef={}; M2coef={}; Dcoef={}
for c in range(3):
    v=vrep[c]; iv=li[v]
    cnt=np.zeros(16)
    for ib in range(16): cnt[tp_loc[iv,ib]]+=1.0
    M2coef[c]=cnt/osz
    t0_=tp_loc[iv,0]; M0coef[c]=np.eye(16)[t0_]/osz[t0_]
    td=tp_loc[iv,iv]; Dcoef[c]=np.eye(16)[td]/osz[td]
FAM={'M0':M0coef,'M2':M2coef,'D':Dcoef,'ONE':{c:np.ones(16) for c in range(3)}}
# local blocks per family/component/type
def lblock(alpha,coef):
    if alpha==0: return np.tensordot(coef,B0,axes=(0,0))
    if alpha==1: return np.tensordot(coef,B1,axes=(0,0))
    return np.array([[np.dot(coef,lam[alpha-2])]],dtype=complex)
Blk={}
for fam,tab in FAM.items():
    Blk[fam]=[[lblock(a,tab[c]) for c in range(3)] for a in range(5)]
# ---- compression with tensor-contraction (no Kronecker build) ----
cache={}
def compress(alpha,part,fam,word):
    key=(fam,alpha,part,word)
    v=cache.get(key)
    if v is not None: return v
    Q=Qs[(alpha,part)]
    c=len(word); n=Q.shape[0]
    m=Q.shape[1]
    if c==0: res=np.ones((1,1),dtype=complex)
    else:
        T=Q.reshape((nn[alpha],)*c+(m,))
        T=np.ascontiguousarray(T)
        for s in range(c):
            B=Blk[fam][alpha][word[s]]
            T=np.tensordot(B,T,axes=([1],[s]))
            T=np.moveaxis(T,0,s)
        T=np.ascontiguousarray(T).reshape((nn[alpha]**c,m))
        res=Q.conj().T@T
    cache[key]=res
    return res
def build_element(fam,combo):
    types=list(combo)
    cnt=Counter(types)
    weight=1.0
    for c in cnt.values(): weight*=factorial(c)
    weight/=factorial(n_total)
    arrs=sorted(set(itertools.permutations(types)))
    acc=[np.zeros((b[2],b[2]),dtype=complex) for b in blocks]
    for arr in arrs:
        for bi,(sites_by_class,parts,mval,dval) in enumerate(binfo):
            Y=None
            for a in range(5):
                sites=sites_by_class[a]
                if not sites: continue
                word=tuple(arr[s] for s in sites)
                Xa=compress(a,parts[a],fam,word)
                Y=Xa if Y is None else np.kron(Y,Xa)
            acc[bi]+=weight*Y
    return acc
def trblocks(elem):
    return sum(dvals[bi]*np.trace(elem[bi]).real for bi in range(len(blocks)))
# letter orbits
letter_orbits=[]
for combo in itertools.combinations_with_replacement(range(3),n_total):
    cnt=Counter(combo)
    size=factorial(n_total)
    for c in cnt: size//=factorial(cnt[c])
    for typ,count in cnt.items(): size*=vsize[typ]**count
    letter_orbits.append((combo,size))
print('letter orbits',len(letter_orbits))
if mode=='test':
    for combo in [(0,0,0,0,0,0,0),(0,1,2,0,1,2,0),(2,2,2,2,2,2,2)]:
        cnt=Counter(combo)
        for fam,expect in (('D',1.0),('M2',1.0),('M0',1.0 if set(combo)=={0} else 0.0)):
            el=build_element(fam,combo)
            tb=trblocks(el)
            print('combo',combo,'fam',fam,'blocktrace %.6f expected %.1f  t=%.1f'%(tb,expect,time.time()-t0),flush=True)
    # C4
    el=build_element('ONE',(0,)*n_total)
    print('C4 blocktrace %.3f expected %.1f'%(trblocks(el),float(16**n_total)),flush=True)
    print('cache size',len(cache))
    sys.exit(0)
# ---- full build ----
res={}
for fam in ('M0','M2','D'):
    res[fam]=[]
    cache.clear()
    for combo,size in letter_orbits:
        el=build_element(fam,combo)
        res[fam].append(el)
        print('fam',fam,'combo',combo,'trace %.6f t=%.1f'%(trblocks(el),time.time()-t0),flush=True)
    cache.clear()
C4=build_element('ONE',(0,)*n_total)
print('C4 trace %.3f expected %.0f'%(trblocks(C4),float(16**n_total)),flush=True)
with open('n7_elements.pkl','wb') as f:
    pickle.dump({'letter_orbits':letter_orbits,'M0':res['M0'],'M2':res['M2'],'D':res['D'],'C4':C4,'dvals':dvals},f,protocol=4)
print('saved n7_elements.pkl; total t=%.1f s'%(time.time()-t0))
