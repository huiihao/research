"""Stage 9: the orbit algebra of G=H~ wr S7 on basis tuples X=(Z4^2)^7.

Question 1: how many orbits does G have on X (single tuples)?
Question 2: how many orbits on X x X (phase-free orbitals)?
Question 3: how many phase-consistent invariant operators (commutant dim)?
Question 4: is the invariant algebra diagonal (orbit indicators)?
"""
import numpy as np, itertools, math
from fractions import Fraction

def build_H():
    X4=np.array([[1 if (a+1)%4==b else 0 for b in range(4)] for a in range(4)],dtype=complex)
    Z4=np.diag([1,1j,-1,-1j]).astype(complex)
    labels=[(a,b) for a in range(4) for b in range(4)]
    Pm={(a,b):np.linalg.matrix_power(X4,a)@np.linalg.matrix_power(Z4,b) for a,b in labels}
    def monomial(U):
        M=np.zeros((16,16),dtype=complex)
        for ia,lab in enumerate(labels):
            C=U@Pm[lab]@U.conj().T; best=None
            for ib,lab2 in enumerate(labels):
                cc=np.trace(Pm[lab2].conj().T@C)/4
                d=np.linalg.norm(C-cc*Pm[lab2])
                if best is None or d<best[0]: best=(d,ib,cc)
            M[best[1],ia]=best[2]
        return M
    w4=1j; F=np.array([[w4**(a*b) for b in range(4)] for a in range(4)],dtype=complex)/2
    mons=[monomial(U) for U in (F,Z4,X4)]
    def keym(M): return tuple((round(z.real,8),round(z.imag,8)) for z in M.ravel())
    group={keym(np.eye(16,dtype=complex)):np.eye(16,dtype=complex)}
    frontier=[np.eye(16,dtype=complex)]
    while frontier:
        new=[]
        for A in frontier:
            for B in mons:
                C=A@B; k=keym(C)
                if k not in group: group[k]=C; new.append(C)
        frontier=new
    return list(group.values())

Gs=build_H(); nh=len(Gs)
perms=[np.argmax(np.abs(U),axis=0) for U in Gs]
# phases: column a has nonzero in row perms[a] with phase ph[a]
phs=[U[perms[i],np.arange(16)] for i,U in enumerate(Gs)]
# label orbits under the permutation parts
seen=set(); orbs=[]
for a in range(16):
    if a in seen: continue
    o=frozenset(int(p[a]) for p in perms); seen|=set(o); orbs.append(sorted(o))
orbs.sort(key=len)
sizes=[len(o) for o in orbs]
print('local H~ label orbits:',sizes)

# Q4: twirl of off-diagonal and diagonal matrix units at n=1
def twirl(A):
    M=np.zeros((16,16),dtype=complex)
    for U in Gs: M+=U@A@U.conj().T
    return M/nh
od=0.0
for a in range(16):
    for b in range(16):
        if a==b: continue
        od=max(od,np.linalg.norm(twirl(np.outer(np.eye(16)[a],np.eye(16)[b]))))
print('max norm of twirl of off-diagonal |a><b| (a!=b):',od)
# diagonal twirl should be the orbit indicator (rescaled: each orbit sum of |a><a| divided by...)
diagok=0.0
for o in orbs:
    A=sum(np.outer(np.eye(16)[a],np.eye(16)[a]) for a in o)
    T=twirl(A)
    diagok=max(diagok,np.linalg.norm(T-A))
print('max ||twirl(sum_{a in O}|a><a|) - sum|a><a|||:',diagok)
print('orbit indicators sum:',np.linalg.norm(sum(sum(np.outer(np.eye(16)[a],np.eye(16)[a]) for a in o) for o in orbs)-np.eye(16)))

# Q1 at n=1: number of orbits = len(orbs)=6
print('n=1: orbits on X =',len(orbs))
# Q2 at n=1: phase-free orbitals = (1/|H|) sum_h |Fix(h)|^2
fix=[sum(1 for a in range(16) if p[a]==a) for p in perms]
orb1=sum(f*f for f in fix)/nh
print('n=1: phase-free orbitals of H~ on X x X =',orb1)
# phase-aware commutant at n=1 = 6 (twirl rank)

# cycle index machinery
def partitions(n):
    def rec(rem,maxp):
        if rem==0: yield (); return
        for f in range(min(rem,maxp),0,-1):
            for rest in rec(rem-f,f): yield (f,)+rest
    return list(rec(n,n))
def cycle_index(W,order,n):
    tot=Fraction(0)
    for lam in partitions(n):
        c=Fraction(1); cnt={}
        for l in lam: cnt[l]=cnt.get(l,0)+1
        for l,m in cnt.items():
            c*=Fraction(W[l])**m; c/=Fraction(l)**m; c/=Fraction(math.factorial(m))
        tot+=c
    return tot/Fraction(order**n)
def transfer(phase_on):
    T=np.zeros((256,256),dtype=complex)
    for h in range(nh):
        p=perms[h]; ph=phs[h]
        for a in range(16):
            for b in range(16):
                pa=int(p[a]); pb=int(p[b])
                w=(ph[a]*np.conj(ph[b])) if phase_on else 1.0
                T[a*16+b, pa*16+pb]+=w
    return T
def traces(M,lm=7):
    out={}; A=np.eye(M.shape[0],dtype=complex)
    for l in range(1,lm+1):
        A=A@M; out[l]=np.trace(A)
    return out
for phase_on,name in [(False,'phase-free'),(True,'phase-aware')]:
    W=traces(transfer(phase_on))
    Wint={l:int(round(W[l].real)) for l in range(1,8)}
    ci=cycle_index(Wint,nh,7)
    print(f'{name}: W_l={[Wint[l] for l in range(1,8)]}  cycle-index count n=7 =',ci,float(ci))

# Q1 at n=7: orbits of G on X = multisets of 7 local orbits
from math import comb
print('n=7: orbits of G on X = C(12,7) =',comb(12,7))
# orbit sizes of these 792 orbits
sizes7=[]
for counts in itertools.combinations_with_replacement(range(6),7):
    from collections import Counter
    c=Counter(counts)
    mult=math.factorial(7)
    for m in c.values(): mult//=math.factorial(m)
    sz=mult
    for j,m in c.items(): sz*=sizes[j]**m
    sizes7.append(sz)
print('n=7: orbit size sum =',sum(sizes7),' vs 16^7 =',16**7, ' #orbits =',len(sizes7))
print('orbit size min/max:',min(sizes7),max(sizes7))
