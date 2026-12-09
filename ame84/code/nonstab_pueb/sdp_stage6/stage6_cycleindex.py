"""Stage 6: global phase-aware Burnside/cycle-index sum for H~ wr S7.

For a local monomial group H with action |a> -> phi_h(a)|h(a)>, the commutant
dimension of the global representation on (C^16)^{otimes 7} is
   dim = (1/|H|^7) sum_{lambda |- 7} prod_l W_l^{m_l} / (l^{m_l} m_l!)
with W_l = Tr(T^l), T[(a,b),(a',b')] = sum_h phi_h(a) conj(phi_h(b))
                               * delta_{h(a),a'} delta_{h(b),b'}.
The trivial-irrep multiplicity is the same with V_l = Tr(U^l),
U[a,a'] = sum_{h: h(a)=a'} phi_h(a).
"""
import numpy as np, itertools, math
from fractions import Fraction
X4=np.array([[1 if (a+1)%4==b else 0 for b in range(4)] for a in range(4)],dtype=complex)
Z4=np.diag([1,1j,-1,-1j]).astype(complex)
labels=[(a,b) for a in range(4) for b in range(4)]
Pm={(a,b):np.linalg.matrix_power(X4,a)@np.linalg.matrix_power(Z4,b) for a,b in labels}
def monomial(U):
    M=np.zeros((16,16),dtype=complex); perm=np.zeros(16,dtype=int); ph=np.zeros(16,dtype=complex)
    for ia,lab in enumerate(labels):
        C=U@Pm[lab]@U.conj().T; best=None
        for ib,lab2 in enumerate(labels):
            cc=np.trace(Pm[lab2].conj().T@C)/4
            d=np.linalg.norm(C-cc*Pm[lab2])
            if best is None or d<best[0]: best=(d,ib,cc)
        d,ib,cc=best; M[ib,ia]=cc; perm[ia]=ib; ph[ia]=cc
    return M,perm,ph
w4=1j; F=np.array([[w4**(a*b) for b in range(4)] for a in range(4)],dtype=complex)/2
gens=[F,Z4,X4]
mons=[monomial(U)[0] for U in gens]
def keym(M): return tuple(np.round(M.ravel(),8).tolist())
group={keym(np.eye(16,dtype=complex)):np.eye(16,dtype=complex)}
frontier=[np.eye(16,dtype=complex)]
while frontier:
    new=[]
    for A in frontier:
        for B in mons:
            C=A@B; k=keym(C)
            if k not in group: group[k]=C; new.append(C)
    frontier=new
Gs=list(group.values())
perms=[]; phases=[]
for M in Gs:
    perm=np.argmax(np.abs(M),axis=0); ph=M[perm,np.arange(16)]
    perms.append(perm); phases.append(ph)
print('local monomial group size',len(Gs))
# transfer matrix T (256x256) and U (16x16)
T=np.zeros((256,256),dtype=complex); U=np.zeros((16,16),dtype=complex)
for h,(perm,ph) in enumerate(zip(perms,phases)):
    for a in range(16):
        for b in range(16):
            T[a*16+b, perm[a]*16+perm[b]]+=ph[a]*np.conj(ph[b])
    for a in range(16): U[a,perm[a]]+=ph[a]
def cycles(n):
    def parts(rem,maxp):
        if rem==0: yield (); return
        for f in range(min(rem,maxp),0,-1):
            for rest in parts(rem-f,f): yield (f,)+rest
    return list(parts(n,n))
def multinom_coeff(lam,n):
    from collections import Counter
    c=Counter(lam); val=Fraction(1)
    for l,m in c.items(): val*= Fraction(1, (l**m)*math.factorial(m))
    return val
def count_from_W(Ws,order,nsites=7):
    tot=Fraction(0)
    for lam in cycles(nsites):
        c=multinom_coeff(lam,nsites)
        for l in lam: c*= Fraction(Ws[l]).limit_denominator(10**15)
        tot+=c
    return tot/Fraction(order**nsites)
# numerical powers of T
def traces(M,maxl):
    out={}; A=np.eye(M.shape[0],dtype=complex)
    for l in range(1,maxl+1):
        A=A@M; out[l]=np.trace(A)
    return out
WT=traces(T,7); WU=traces(U,7)
print('W_l =',{l:round(WT[l].real,6) for l in range(1,8)})
print('V_l =',{l:round(WU[l].real,6) for l in range(1,8)})
# exact rational check via rounding (values should be integers)
Wint={l:int(round(WT[l].real)) for l in range(1,8)}
Vint={l:int(round(WU[l].real)) for l in range(1,8)}
print('W_l integer?',{l:(abs(WT[l]-Wint[l])<1e-6) for l in range(1,8)})
print('V_l integer?',{l:(abs(WU[l]-Vint[l])<1e-6) for l in range(1,8)})
def idx_from_int(Vs,order):
    tot=Fraction(0)
    for lam in cycles(7):
        c=multinom_coeff(lam,7)
        for l in lam: c*= Fraction(Vs[l])
        tot+=c
    return tot/Fraction(order**7)
print('phase-aware commutant dimension =',idx_from_int(Wint,len(Gs)),float(idx_from_int(Wint,len(Gs))))
print('phase-aware trivial multiplicity =',idx_from_int(Vint,len(Gs)),float(idx_from_int(Vint,len(Gs))))
# phase-free Sp control
def det(A): return (A[0][0]*A[1][1]-A[0][1]*A[1][0])%4
def mul(A,B): return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(2))%4 for j in range(2)) for i in range(2))
J=((0,1),(3,0))
def is_sp(A):
    AT=tuple(zip(*A)); return mul(mul(AT,J),A)==tuple(tuple(x%4 for x in r) for r in J)
Sp=[A for A in [((a,b),(c,d)) for a,b,c,d in itertools.product(range(4),repeat=4)] if det(A)%2==1 and is_sp(A)]
def act(A,v): return ((A[0][0]*v[0]+A[0][1]*v[1])%4,(A[1][0]*v[0]+A[1][1]*v[1])%4)
# phase-free: W_l = sum_orbit |O|^l
seen=set(); orbits=[]
for a in labels:
    for b in labels:
        if (a,b) in seen: continue
        orb=set((act(S,a),act(S,b)) for S in Sp); seen|=orb; orbits.append(len(orb))
# correct phase-free transfer: T_Sp has 16 nonzero eigenvalues all |Sp|, so
# W_l = n_orbits * |Sp|^l (NOT sum |O|^l)
Wfree={l:len(orbits)*(len(Sp)**l) for l in range(1,8)}
Vfree={l:3*(len(Sp)**l) for l in range(1,8)}  # 3 single-label orbits
print('phase-free Sp: orbital sizes',orbits)
print('phase-free commutant dimension =',idx_from_int(Wfree,len(Sp)),float(idx_from_int(Wfree,len(Sp))))
print('phase-free trivial multiplicity =',idx_from_int(Vfree,len(Sp)),float(idx_from_int(Vfree,len(Sp))))
