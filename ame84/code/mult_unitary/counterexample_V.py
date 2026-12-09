import numpy as np, itertools, sys

# 5 ququarts = 10 qubits.  Generator j is the Pauli X^x Z^z on 10 qubits with
# action |b> -> i^{x.z} (-1)^{z.b} |b xor x>  (the Hermitian representative).
gens = [(292,363),(802,143),(139,761),(90,1006)]
NQ=10; DIM=1<<NQ
IDX=np.arange(DIM)
PC=np.array([bin(i).count("1") for i in range(DIM)],dtype=np.int64)

def apply_pauli(x,z,v):
    c=1j**((x&z).bit_count()%4)
    sign=np.where((PC[IDX&z]&1)==0,1.0,-1.0)*c
    out=np.empty_like(v); out[IDX]=sign*v[IDX^x]; return out

def pstring(x,z):
    lb={0:'I',1:'X',2:'Z',3:'Y'}
    s=[]
    for i in range(NQ):
        xi=(x>>i)&1; zi=(z>>i)&1
        s.append(lb[(xi<<1)|zi] if False else lb[xi*1+zi*2] if False else ['I','X','Z','Y'][xi+2*zi])
    return ''.join(s)

print("generators as 10-qubit Pauli strings (qubit 0..9; ququarts are bit pairs (0,1),(2,3),...):")
for j,(x,z) in enumerate(gens):
    print(f"  g{j}: x={x:010b} z={z:010b}  phase i^{{{(x&z).bit_count()%4}}}  Pauli {pstring(x,z)}")
print()
print("per-ququart components (x_q,z_q) as 2-bit pairs:")
for j,(x,z) in enumerate(gens):
    comp=[]
    for q in range(5):
        xq=(x>>(2*q))&3; zq=(z>>(2*q))&3
        comp.append(f"q{q}:({xq},{zq})")
    print(f"  g{j}: "+"  ".join(comp))
print()

def comm(g,h):
    x1,z1=g; x2,z2=h
    return ((x1&z2).bit_count()+(x2&z1).bit_count())%2==0
print("pairwise commute:", all(comm(gens[i],gens[j]) for i in range(4) for j in range(i+1,4)))
def fullqu(x,z):
    for q in range(5):
        b=2*q
        if ((x>>b)&1)==0 and ((x>>(b+1))&1)==0 and ((z>>b)&1)==0 and ((z>>(b+1))&1)==0: return False
    return True

# build the 16 group elements as (x,z,phase) by multiplying Hermitian reps
# multiplication: (p1 X^x1 Z^z1)(p2 X^x2 Z^z2) = p1 p2 (-1)^{z1.x2} X^{x1+x2}Z^{z1+z2}
def mul(g1,g2):
    x1,z1,p1=g1; x2,z2,p2=g2
    ph=p1*p2*((-1)**((z1&x2).bit_count()%2))
    return (x1^x2, z1^z2, ph)
group=[(0,0,1.0)]
for j in range(4):
    x,z=gens[j]
    g=(x,z,1j**((x&z).bit_count()%4))
    group=group+[mul(h,g) for h in group]
print("group size",len(group)," distinct supports",len(set((g[0],g[1]) for g in group)))
allsup=all(fullqu(x,z) for (x,z,p) in group[1:])
print("all 15 nontrivial elements full ququart support:", allsup)
# verify each group element squares to identity (Hermitian involution): phase should be +-1 and (x,z)^2 -> phase check
ok=True
for (x,z,p) in group:
    # apply twice to a basis vector and compare
    e=np.zeros(DIM,dtype=complex); e[(x*7+z*13)%DIM]=1.0
    if not np.allclose(apply_pauli(x,z,apply_pauli(x,z,e)), e):
        ok=False; print("not involution",x,z,p)
print("all group elements are involutions:",ok)

# projector P = (1/16) sum_s s, built by applying to identity matrix
P=np.zeros((DIM,DIM),dtype=complex)
for (x,z,p) in group:
    # operator = p * X^x Z^z in the convention apply_pauli uses with the Hermitian phase:
    # apply_pauli applies c*X^x Z^z with c=i^{x.z}; our stored p may differ by +-1.
    # Build the operator matrix directly from apply_pauli-like action and the stored phase:
    c=p
    sign=np.where((PC[IDX&z]&1)==0,1.0,-1.0)*c
    # row b: (op)[b, b xor x] = sign[b]
    P[IDX, IDX^x] += sign
P/=16.0
print("projector: trace",np.trace(P).real," ||P^2-P||",np.linalg.norm(P@P-P)," ||P-P^dag||",np.linalg.norm(P-P.conj().T))
print("rank",np.linalg.matrix_rank(P,tol=1e-8))

def marg(P,A,n=5):
    A=list(A); rest=[p for p in range(n) if p not in A]
    perm=A+[n+p for p in A]+rest+[n+p for p in rest]
    dA=4**len(A); dR=4**len(rest)
    T=P.reshape((4,)*(2*n)).transpose(*perm).reshape(dA,dA,dR,dR)
    return np.einsum('abcc->ab',T)
S=(0,1,2,3,4)
print("\nfive 4-party marginals of P/64 (target I/256):")
maxdev=0
for A in itertools.combinations(S,4):
    m=marg(P,A)/64.0
    dev=np.linalg.norm(m-np.eye(256)/256)
    maxdev=max(maxdev,dev)
    print(f"  A={A}: ||m - I/256|| = {dev:.3e}")
print("max marginal deviation:",maxdev)
# no weight-1 logicals
bad=[]
for q in range(5):
    for ax in range(4):
        for az in range(4):
            if ax==0 and az==0: continue
            x=ax<<(2*q); z=az<<(2*q)
            if all(comm((x,z),g) for g in gens):
                bad.append((q,ax,az))
print("weight-1 Paulis commuting with all generators:",bad,"=> no weight-1 logicals" if not bad else "")
