"""Stage 2: exact Hermitian-part moment identities and swap relations.

For P_a = E1(a) + i E2(a), with P_a P_b = i^{B(a,b)} P_{a+b} = (c+is) P_{a+b}:
   (A) E1aE1b - E2aE2b = c P_{a+b}
   (B) E1aE2b + E2aE1b = s P_{a+b}
   (C) E1bE1a - E2bE2a = c P_{a+b}
   (D) E1bE2a + E2bE1a = -s P_{a+b}
with c=cos(pi B/2), s=sin(pi B/2).  Tracing with rho gives linear relations among
M11,M22,M12,M21 and T_{a+b}=Tr(rho P_{a+b}).  Hermiticity gives
G_{a,b}=conj(G_{b,a}), hence Im orbit sums vanish on swap-closed orbits.
"""
import numpy as np, itertools
np.set_printoptions(precision=6,suppress=True)
X=np.array([[1 if (a+1)%4==b else 0 for b in range(4)] for a in range(4)],dtype=complex)
Z=np.diag([1,1j,-1,-1j]).astype(complex)
Wl={(a,b):np.linalg.matrix_power(X,a)@np.linalg.matrix_power(Z,b) for a in range(4) for b in range(4)}
def global_P(label,n):
    out=np.array([[1.0+0j]])
    for p in range(n): out=np.kron(out,Wl[(label[2*p]%4,label[2*p+1]%4)])
    return out
def parts(P):
    Pd=P.conj().T; return (P+Pd)/2,(P-Pd)/(2j)
# AME(4,4) state
mul=[[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]]
psi=np.zeros(4**4,dtype=complex)
for x in range(4):
    for y in range(4):
        psi[((x*4+y)*4+(x^y))*4+(x^mul[2][y])]=0.25
psi=psi.reshape(-1); n=4
rng=np.random.default_rng(0)
def Bform(l1,l2,P):
    return sum(l1[2*p]*l2[2*p+1]-l1[2*p+1]*l2[2*p] for p in range(P))%4
def add_labels(l1,l2,P):
    return tuple((l1[i]+l2[i])%4 for i in range(2*P))
res=[]
for _ in range(200):
    a=[0]*(2*n); b=[0]*(2*n)
    for s in rng.choice(n,size=int(rng.integers(1,3)),replace=False):
        a[2*s],a[2*s+1]=int(rng.integers(4)),int(rng.integers(4))
        b[2*s],b[2*s+1]=int(rng.integers(4)),int(rng.integers(4))
    a=tuple(a); b=tuple(b)
    Pa=global_P(a,n); Pb=global_P(b,n)
    E1a,E2a=parts(Pa); E1b,E2b=parts(Pb)
    M11=np.vdot(psi,E1a@(E1b@psi)).real; M22=np.vdot(psi,E2a@(E2b@psi)).real
    M12=np.vdot(psi,E1a@(E2b@psi)).real; M21=np.vdot(psi,E2a@(E1b@psi)).real
    c0=add_labels(a,b,n); Pc=global_P(c0,n)
    T=np.vdot(psi,Pc@psi)
    B=Bform(a,b,n); c=np.cos(np.pi*B/2); s=np.sin(np.pi*B/2)
    r1=M11-M22-c*T; r2=M12+M21-s*T
    # (C,D)
    r3=(np.vdot(psi,E1b@(E1a@psi)).real-np.vdot(psi,E2b@(E2a@psi)).real)-c*T
    r4=(np.vdot(psi,E1b@(E2a@psi)).real+np.vdot(psi,E2b@(E1a@psi)).real)+s*T
    # swap: G_ab = conj(G_ba)
    Gab=np.vdot(psi,Pa.conj().T@(Pb@psi)); Gba=np.vdot(psi,Pb.conj().T@(Pa@psi))
    r5=abs(Gab-np.conj(Gba))
    res.append([abs(r1),abs(r2),abs(r3),abs(r4),r5])
res=np.array(res)
print('AME(4,4) identity residuals (200 random pairs): max per relation',res.max(axis=0))
print('  overall max',res.max())

# n=7 relation-count statistics in the Sp pair-orbit basis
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
def Bform2(v,w): return (v[0]*w[1]-v[1]*w[0])%4
def orbits(elems,group,action):
    elems=list(elems); seen=set(); out=[]
    for x in elems:
        if x in seen: continue
        orb=set(action(g,x) for g in group); seen|=orb; out.append(sorted(orb))
    return out
labels=[(a,b) for a in range(4) for b in range(4)]
po=orbits([(a,b) for a in labels for b in labels],sp,lambda g,p:(act(g,p[0]),act(g,p[1])))
types=[]
for orb in po:
    a,b=orb[0]
    types.append(dict(a0=(a==(0,0)),b0=(b==(0,0)),eq=(a==b),
                      sumzero=((a[0]+b[0])%4==0 and (a[1]+b[1])%4==0),
                      B=Bform2(a,b),swap=all((y,x) in set(orb) for (x,y) in orb)))
n7=7; delta=4
ind=np.array([[0 if t['a0'] else 1,0 if t['b0'] else 1,0 if t['eq'] else 1,
               (0 if (t['a0'] or t['b0']) else 1),(0 if (t['a0'] or t['b0'] or (not t['eq'])) else 1),
               1 if t['sumzero'] else 0] for t in types],dtype=int)
Bs=np.array([t['B'] for t in types],dtype=int)
surv=0; stat={'B_even_sumlow':0,'B_odd_sumlow':0,'sum0':0,'swapfixed':0,'other':0}
swaptype=[i for i,t in enumerate(types) if t['swap']]
# swap involution on types
swapinv={}
for i,t in enumerate(types):
    rep=(types[i]['a0'],types[i]['b0'],types[i]['eq'],types[i]['sumzero'],types[i]['B'])
    # find the type of the swapped representative
    a=(0,0) if t['a0'] else None
# build explicit swapped types via representatives
reps=[t for t in types]
def swap_rep(i):
    return None
# simpler: map each type index to the type of (b,a) using a stored representative
rep_pairs=[po[i][0] for i in range(16)]
swap_idx=[]
for i,(a,b) in enumerate(rep_pairs):
    tgt=(b,a); found=None
    for j in range(16):
        if tgt in set(po[j]): found=j; break
    swap_idx.append(found)
print('swap involution on the 16 types:',swap_idx)
for ms in itertools.combinations_with_replacement(range(16),n7):
    cnt=np.bincount(ms,minlength=16)
    wa=int(ind[:,0]@cnt); wb=int(ind[:,1]@cnt); wab=int(ind[:,2]@cnt)
    if not ((wa==0 or wa>=delta) and (wb==0 or wb>=delta) and (wab==0 or wab>=delta)): continue
    surv+=1
    s0=int(ind[:,5]@cnt)  # sites with a+b=0
    wsum=n7-s0
    Btot=int(Bs@cnt)%4
    # swap-fixed multiset?
    m2=tuple(sorted(swap_idx[k] for k in ms))
    sw=(m2==tuple(sorted(ms)))
    if sw: stat['swapfixed']+=1
    if wsum==0: stat['sum0']+=1
    elif wsum<delta:
        stat['B_even_sumlow' if Btot%2==0 else 'B_odd_sumlow']+=1
    else: stat['other']+=1
print('surviving multisets',surv)
print('relation statistics:',stat)
