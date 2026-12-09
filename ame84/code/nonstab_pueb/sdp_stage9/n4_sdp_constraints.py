"""Gate 1: n=4 control SDP assembly and SCS solve.

Variables x (1678 real): fixed components (224) + transpose pairs (727 x 2).
Constraints: C1, C2 (per letter orbit), C3=C66a, C4=C66b, Eq69 KL (>=, equality j=2);
pure zeros and Eq65 already eliminated by the component parameterization.
PSD: 108 Hermitian blocks X_rho(x) >> 0 (CVXPY/SCS).
"""
import numpy as np, itertools, pickle, time, sys
import cvxpy as cp
src=open('n4_blocks_test.py').read()
cut=src.index('tests=[(0,0,0,0)')
exec(src[:cut])
# ---- local data (types, permutations, phases) ----
def det(A): return (A[0][0]*A[1][1]-A[0][1]*A[1][0])%4
def mm(A,B): return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(2))%4 for j in range(2)) for i in range(2))
J=((0,1),(3,0))
def is_sp(A):
    AT=tuple(zip(*A)); return mm(mm(AT,J),A)==tuple(tuple(x%4 for x in r) for r in J)
labels=[(a,b) for a in range(4) for b in range(4)]
Sp=[A for A in [((a,b),(c,d)) for a,b,c,d in itertools.product(range(4),repeat=4)] if det(A)%2==1 and is_sp(A)]
def vact(S,v): return ((S[0][0]*v[0]+S[0][1]*v[1])%4,(S[1][0]*v[0]+S[1][1]*v[1])%4)
def act2(S,a,b): return vact(S,a),vact(S,b)
def lorbits_of_pairs():
    seen=set(); out=[]
    for a in labels:
        for b in labels:
            if (a,b) in seen: continue
            o=set(act2(S,a,b) for S in Sp); seen|=o; out.append(sorted(o))
    return out
lorb=lorbits_of_pairs()
ltype={}
for t,o in enumerate(lorb):
    for p in o: ltype[p]=t
def sub(u,v): return ((u[0]-v[0])%4,(u[1]-v[1])%4)
def neg(u): return ((-u[0])%4,(-u[1])%4)
def induced(fn): return [ltype[fn(*o[0])] for o in lorb]
p1=induced(lambda a,b:(a,sub(a,b)))
p2=induced(lambda a,b:(neg(b),neg(a)))
# local type table for pairs of labels
tp_loc=np.zeros((16,16),dtype=int)
for ia,la in enumerate(labels):
    for ib,lb in enumerate(labels): tp_loc[ia,ib]=ltype[(la,lb)]
# vector orbits for letters
vtype={}
for v in labels:
    if v==(0,0): vtype[v]='z'
    elif v in [vact(S,(2,0)) for S in Sp]: vtype[v]='h'
    else: vtype[v]='p'
vsize={'z':1,'h':3,'p':12}
# letter orbit multiset: 15 multisets of 4 over {z,h,p} with representative vectors
vrep={'z':(0,0),'h':(2,0),'p':(1,0)}
letter_orbits=[]
for combo in itertools.combinations_with_replacement('zhp',4):
    cnt={c:combo.count(c) for c in 'zhp'}
    from math import factorial
    size=factorial(4)
    for c in 'zhp': size//=factorial(cnt[c])
    for c in 'zhp': size*=vsize[c]**(cnt[c])
    labs=[vrep[c] for c in combo]
    letter_orbits.append((combo,size,tuple(labs)))
print('letter orbits:',len(letter_orbits))
# ---- components/vars ----
with open('n4_components.pkl','rb') as f: C=pickle.load(f)
free_roots=C['free_roots']; fixed=C['fixed']; pairs=C['pairs']; c0=C['c0']; members=C['members']; mults=C['mults']
idx={m:i for i,m in enumerate(mults)}
with open('n4_vars.pkl','rb') as f: V=pickle.load(f)
fixed_vars=V['fixed_vars']; pairs=V['pairs']; xw=V['xw']; root_index=V['root_index']
nvar=len(xw)
comp=np.load('n4_component_sums.npz',allow_pickle=True)
roots=list(comp['roots']); sums=comp['sums']
Norb=len(mults)
# labels are (a,b); a[s] is a label tuple; tp_loc indexed by label index
li={l:i for i,l in enumerate(labels)}
def jidx(labsA,labsB): return idx[tuple(sorted(tp_loc[li[labsA[s]],li[labsB[s]]] for s in range(4)))]
# ---- constraint functionals ----
eqs=[]; ineqs=[]  # each: (L complex vector length Norb, rhs, tag)
def unit(j):
    v=np.zeros(Norb,dtype=complex); v[j]=1.0; return v
# C1: gamma_{a0}=gamma_{aa} for each letter orbit
for combo,size,labs in letter_orbits:
    L=np.zeros(Norb,dtype=complex)
    j0=idx[tuple(sorted(tp_loc[li[labs[s]],li[labels[0]]] for s in range(4)))]  # (a,0): b=0 label
    ja=idx[tuple(sorted(tp_loc[li[labs[s]],li[labs[s]]] for s in range(4)))]
    L[j0]+=1; L[ja]-=1
    eqs.append((L,0.0,'C1 '+str(combo)))
# C2: row sums for each letter orbit
t0=time.time()
for combo,size,labs in letter_orbits:
    L=np.zeros(Norb,dtype=complex)
    la=[li[labs[s]] for s in range(4)]
    for b in itertools.product(range(16),repeat=4):
        ts=tuple(sorted(tp_loc[la[s],b[s]] for s in range(4)))
        L[idx[ts]]+=1.0
    ja=idx[tuple(sorted(tp_loc[li[labs[s]],li[labs[s]]] for s in range(4)))]
    L[ja]-=256.0
    eqs.append((L,0.0,'C2 '+str(combo)))
print('C2 rows built t=%.1f'%(time.time()-t0))
# C3: sum_a gamma_aa = 256
L=np.zeros(Norb,dtype=complex)
for combo,size,labs in letter_orbits:
    ja=idx[tuple(sorted(tp_loc[li[labs[s]],li[labs[s]]] for s in range(4)))]
    L[ja]+=size
eqs.append((L,256.0,'C3'))
# C4: sum_ab gamma_ab = 65536
from collections import Counter
osz=[len(o) for o in lorb]
def orbit_size(mult):
    cnts=Counter(mult); p=1
    from math import factorial
    p=factorial(4)
    for c in cnts.values(): p//=factorial(c)
    for t in mult: p*=osz[t]
    return p
L=np.zeros(Norb,dtype=complex)
for j,m in enumerate(mults): L[j]=orbit_size(m)
eqs.append((L,65536.0,'C4'))
# Eq69 KL
def kraw(j,i,n,q):
    from math import comb
    return sum(((-1)**al)*(q-1)**(j-al)*comb(i,al)*comb(n-i,j-al) for al in range(j+1))
A_forms=[]
for wt in range(5):
    L=np.zeros(Norb,dtype=complex)
    for combo,size,labs in letter_orbits:
        if combo.count('z')==4-wt:
            j0=idx[tuple(sorted(tp_loc[li[labs[s]],li[labels[0]]] for s in range(4)))]
            L[j0]+=size
    A_forms.append(L)
for j in range(5):
    L=np.zeros(Norb,dtype=complex)
    for i in range(5): L+=kraw(j,i,4,16)*A_forms[i]/256.0
    L-=A_forms[j]
    if j==2: eqs.append((L,0.0,'KL j=2'))
    else: ineqs.append((L,0.0,'KL j=%d'%j))
print('constraints: %d eq, %d ineq'%(len(eqs),len(ineqs)))
# ---- build rows in x ----
def to_rows(L,rhs):
    Ac={r:sum(L[j] for j in members[r]) for r in free_roots}
    const=Ac[c0]
    cre=np.zeros(nvar); cim=np.zeros(nvar)
    for k,r in enumerate(fixed_vars):
        cre[k]=Ac[r].real; cim[k]=Ac[r].imag
    base=len(fixed_vars)
    for pi,(r,tr) in enumerate(pairs):
        Ar=Ac[r]; At=Ac[tr]
        cx=Ar+At; cy=1j*(Ar-At)
        cre[base+2*pi]=cx.real; cim[base+2*pi]=cx.imag
        cre[base+2*pi+1]=cy.real; cim[base+2*pi+1]=cy.imag
    bre=rhs-const.real; bim=-const.imag
    return cre,cim,bre,bim
Aeq=[]; beq=[]; Aineq=[]; bineq=[]
for L,rhs,tag in eqs:
    cre,cim,bre,bim=to_rows(L,rhs)
    Aeq.append(cre); beq.append(bre)
    Aeq.append(cim); beq.append(bim)
for L,rhs,tag in ineqs:
    cre,cim,bre,bim=to_rows(L,rhs)
    Aineq.append(cre); bineq.append(bre)
Aeq=np.array(Aeq); beq=np.array(beq); Aineq=np.array(Aineq); bineq=np.array(bineq)
print('Aeq',Aeq.shape,'Aineq',Aineq.shape)
print('witness eq residual max %.2e ; ineq min %.2e'%(
    np.max(np.abs(Aeq@xw-beq)) if len(beq) else 0,
    np.min(Aineq@xw-bineq) if len(bineq) else 0))
np.savez('n4_sdp_constraints.npz',Aeq=Aeq,beq=beq,Aineq=Aineq,bineq=bineq,xw=xw)
print('saved n4_sdp_constraints.npz')
EOF
