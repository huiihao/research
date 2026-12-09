"""Stage 1: multiset invariant basis, pure zeros, lifted Hamming rank."""
import numpy as np, itertools
from math import comb
from collections import Counter, defaultdict

X=np.array([[1 if (a+1)%4==b else 0 for b in range(4)] for a in range(4)],dtype=complex)
Z=np.diag([1,1j,-1,-1j]).astype(complex)
labels=[(a,b) for a in range(4) for b in range(4)]
def det(A): return (A[0][0]*A[1][1]-A[0][1]*A[1][0])%4
gl=[]
for a,b,c,d in itertools.product(range(4),repeat=4):
    A=((a,b),(c,d))
    if det(A)%2==1: gl.append(A)
J=((0,1),(3,0))
def mm(A,B): return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(2))%4 for j in range(2)) for i in range(2))
def is_sp(A):
    AT=tuple(zip(*A)); return mm(mm(AT,J),A)==tuple(tuple(x%4 for x in r) for r in J)
sp=[A for A in gl if is_sp(A)]
def act(A,v): return ((A[0][0]*v[0]+A[0][1]*v[1])%4,(A[1][0]*v[0]+A[1][1]*v[1])%4)
def Bform(v,w): return (v[0]*w[1]-v[1]*w[0])%4
def orbits(elems,group,action):
    elems=list(elems); seen=set(); out=[]
    for x in elems:
        if x in seen: continue
        orb=set(action(g,x) for g in group); seen|=orb; out.append(sorted(orb))
    return out
po=orbits([(a,b) for a in labels for b in labels],sp,lambda g,p:(act(g,p[0]),act(g,p[1])))
types=[]
for orb in po:
    a,b=orb[0]
    swap_closed=all((y,x) in set(orb) for (x,y) in orb)
    types.append(dict(rep=(a,b),size=len(orb),a0=(a==(0,0)),b0=(b==(0,0)),eq=(a==b),
                      B=Bform(a,b),swap=swap_closed))
print('Sp pair orbit types:')
for t in types: print('  ',t)
print('swap-closed orbits:',sum(1 for t in types if t['swap']),'/',len(types))

n=7; delta=4
# per-type local indicators: a nontrivial, b nontrivial, a != b (ab=1), both nontrivial, both eq
ind=np.array([[0 if t['a0'] else 1, 0 if t['b0'] else 1, 0 if t['eq'] else 1,
               (0 if (t['a0'] or t['b0']) else 1), (0 if (t['a0'] or t['b0'] or (not t['eq'])) else 1)]
              for t in types],dtype=int)
Bs=np.array([t['B'] for t in types],dtype=int)
survive=0; keys=Counter(); sp_per_key=Counter()
total=0
for ms in itertools.combinations_with_replacement(range(16),n):
    total+=1
    cnt=Counter(ms)
    v=np.zeros(16,dtype=int)
    for k,c in cnt.items(): v[k]=c
    wa=int(ind[:,0]@v); wb=int(ind[:,1]@v); wab=int(ind[:,2]@v)
    both=int(ind[:,3]@v); eq=int(ind[:,4]@v)
    # Hamming key (i,j,t,p)
    key=(wa,wb,both,eq)
    keys[key]+=1; sp_per_key[key]+=1
    ok=(wa==0 or wa>=delta) and (wb==0 or wb>=delta) and (wab==0 or wab>=delta)
    if ok: survive+=1
print(f'multisets n={n}: {total:,}; after pure zeros (delta={delta}): {survive:,}')
print('distinct Hamming keys (i,j,t,p):',len(keys))
print('Sp multisets per Hamming key (first 10):',list(sp_per_key.items())[:10])

# Hamming z-relaxation equality rank on the aggregated variables
from math import comb as C
def binom(n,k):
    if k<0 or k>n: return 0
    return C(n,k)
def kraw(j,i,n,q):
    return sum(((-1)**al)*(q-1)**(j-al)*binom(i,al)*binom(n-i,j-al) for al in range(j+1))
II=[]
for i in range(n+1):
    for j in range(n+1):
        for t in range(max(0,i+j-n),min(i,j)+1):
            for p in range(t+1):
                II.append((i,j,t,p))
print('Hamming II size',len(II))
Hkey={k:m for m,k in enumerate(II)}
rows=[]
def add(entries):
    r=np.zeros(len(II)); 
    for k,c in entries: r[Hkey[k]]+=c
    rows.append(r)
# normalization and structure
add([((0,0,0,0),1.0)])
for i in range(1,n+1):
    add([((i,0,0,0),1.0),((i,i,i,i),-1.0)])
# row sums
for k in range(n+1):
    e=[(key,1.0) for key in II if key[0]+key[1]-key[2]-key[3]==k]
    e.append(((k,0,0,0),-4.0**n))
    add(e)
# KL/MacWilliams j=0..delta-1
for j in range(delta):
    e=[]
    for i in range(n+1):
        kk=kraw(j,i,n,16)
        if kk: e.append(((i,0,0,0),kk*4.0**(-n)))
    e.append(((j,0,0,0),-1.0))
    add(e)
M=np.array(rows)
print('equality constraints',M.shape,'rank',np.linalg.matrix_rank(M,tol=1e-12))
print('free Hamming variables after equalities',len(II)-np.linalg.matrix_rank(M,tol=1e-12))
# rank of the lifted Sp system = same rank (partition map); free Sp vars = survive - rank (if constraints only)
print('lifted Sp system: variables',survive,'same rank',np.linalg.matrix_rank(M,tol=1e-12),
      'free',survive-np.linalg.matrix_rank(M,tol=1e-12))
np.save('types.npy',np.array([(t['rep'][0][0],t['rep'][0][1],t['rep'][1][0],t['rep'][1][1],
                                t['size'],t['B'],int(t['swap']),int(t['a0']),int(t['b0']),int(t['eq'])) for t in types]))
