"""Stage 5: module decompositions and local phase-aware Clifford commutant."""
import numpy as np, itertools
from collections import Counter
X4=np.array([[1 if (a+1)%4==b else 0 for b in range(4)] for a in range(4)],dtype=complex)
Z4=np.diag([1,1j,-1,-1j]).astype(complex)
labels=[(a,b) for a in range(4) for b in range(4)]
Pm={(a,b):np.linalg.matrix_power(X4,a)@np.linalg.matrix_power(Z4,b) for a,b in labels}
# --- group, classes, characters (as validated) ---
def det(A): return (A[0][0]*A[1][1]-A[0][1]*A[1][0])%4
def mul(A,B): return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(2))%4 for j in range(2)) for i in range(2))
def inv(A):
    d=det(A)%4; di={1:1,3:3}[d]
    adj=((A[1][1], (-A[0][1])%4),((-A[1][0])%4, A[0][0]))
    return tuple(tuple((di*adj[i][j])%4 for j in range(2)) for i in range(2))
J=((0,1),(3,0))
def is_sp(A):
    AT=tuple(zip(*A)); return mul(mul(AT,J),A)==tuple(tuple(x%4 for x in r) for r in J)
G=[A for A in [((a,b),(c,d)) for a,b,c,d in itertools.product(range(4),repeat=4)] if det(A)%2==1 and is_sp(A)]
seen=set(); classes=[]
for g in G:
    if g in seen: continue
    cl=set(mul(mul(h,g),inv(h)) for h in G); seen|=cl; classes.append(sorted(cl))
cid={}
for i,cl in enumerate(classes):
    for g in cl: cid[g]=i
ncls=len(classes); sizes=np.array([len(c) for c in classes])
N=np.zeros((ncls,ncls,ncls))
for i in range(ncls):
    x=classes[i][0]
    for j in range(ncls):
        for y in classes[j]: N[i,j,cid[mul(x,y)]]+=1
    N[i]*=sizes[i]
c=np.zeros_like(N)
for k in range(ncls): c[:,:,k]=N[:,:,k]/sizes[k]
B=[]
for i in range(ncls):
    M=np.zeros((ncls,ncls))
    for j in range(ncls):
        for k in range(ncls): M[j,k]=c[i,j,k]
    B.append(M)
rng=np.random.default_rng(0); R=sum(rng.standard_normal()*M for M in B)
w,V=np.linalg.eig(R); uniq=[]
for q in range(ncls):
    v=V[:,q]; lams=[]; ok=True
    for M in B:
        Mv=M@v; lam=(v.conj()@Mv)/(v.conj()@v); lams.append(lam)
        if np.linalg.norm(Mv-lam*v)>1e-6*np.linalg.norm(Mv)+1e-8: ok=False; break
    if ok and not any(abs(np.vdot(u,v))>0.999 for u,_ in uniq): uniq.append((v,lams))
chars=[]; degs=[]
for v,lams in uniq:
    om=np.array(lams); den=sum(abs(om[k])**2/sizes[k] for k in range(ncls))
    d=float(np.sqrt(len(G)/den)); chi=np.array([d*om[k]/sizes[k] for k in range(ncls)])
    chars.append(chi); degs.append(round(d,6))
order=sorted(range(ncls), key=lambda q: degs[q])
chars=[chars[q] for q in order]; degs=[degs[q] for q in order]
def dec(f):
    out=[]
    for q,chi in enumerate(chars):
        m=sum(sizes[k]*f[k]*np.conj(chi[k]) for k in range(ncls))/len(G)
        if abs(m)>1e-6: out.append((degs[q],round(float(m.real),4)))
    return out
def act(A,v): return ((A[0][0]*v[0]+A[0][1]*v[1])%4,(A[1][0]*v[0]+A[1][1]*v[1])%4)
chi_perm=np.array([sum(1 for l in labels if act(cl[0],l)==l) for cl in classes])
print('deg:',degs)
print('C^16 decomposition (d,n):',dec(chi_perm))
chi_sq=np.array([sum(1 for l1 in labels for l2 in labels if act(cl[0],l1)==l1 and act(cl[0],l2)==l2) for cl in classes])*0
# proper pair character: trace of g on C^16 (x) C^16 = chi_perm^2
chi_pair=chi_perm**2
chi_g2=np.array([chi_perm[cid[mul(cl[0],cl[0])]] for cl in classes])
chi_sym=(chi_pair+chi_g2)/2; chi_alt=(chi_pair-chi_g2)/2
print('C^16(x)C^16 decomposition:',dec(chi_pair))
print('Sym^2 decomposition:',dec(chi_sym))
print('Lambda^2 decomposition:',dec(chi_alt))
# orbital module: 16 orbitals on ordered label pairs
seen2=set(); orbs=[]
for a in labels:
    for b in labels:
        if (a,b) in seen2: continue
        orb=set()
        for S in G: orb.add((act(S,a),act(S,b)))
        seen2|=orb; orbs.append(orb)
print('number of orbitals:',len(orbs))
chi_orb=np.array([sum(1 for orb in orbs if all((act(cl[0],a),act(cl[0],b)) in orb for (a,b) in orb)) for cl in classes])
print('orbital module decomposition:',dec(chi_orb))
# --- local Clifford monomial action and commutant dimension ---
w4=1j
F=np.array([[w4**(a*b) for b in range(4)] for a in range(4)],dtype=complex)/2
def monomial(U):
    """16x16 monomial matrix on the label basis: |a> -> chi(a)|S a>, with
       U P_a U^dag = chi(a)^{-1}?  compute from the operator identity."""
    M=np.zeros((16,16),dtype=complex); Slist=[]
    for ia,lab in enumerate(labels):
        C=U@Pm[lab]@U.conj().T
        best=None
        for ib,lab2 in enumerate(labels):
            cc=np.trace(Pm[lab2].conj().T@C)/4
            d=np.linalg.norm(C-cc*Pm[lab2])
            if best is None or d<best[0]: best=(d,ib,cc)
        d,ib,cc=best
        Slist.append((d,ib,cc))
    return Slist
gens=[F,Z4,X4]
mons=[]
for U in gens:
    Slist=monomial(U)
    M=np.zeros((16,16),dtype=complex)
    # operator action on the Hilbert space of labels: (U rho U^dag) -> monomial on Pauli coefficients
    # We build the 16x16 matrix T with T[ib,ia]= coefficient of P_ib in U P_ia U^dag (a permutation*phase)
    for ia,(d,ib,cc) in enumerate(Slist): M[ib,ia]=cc
    mons.append(M)
# generate the monomial group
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
print('monomial Clifford group size on labels:',len(group))
# commutant dimension: matrices M with M U = U M for all U in the group
# solve linear system: sum over group elements constraints; use a basis of 16x16 matrices
Gs=list(group.values())
dim=0
# build the linear map L: M -> list of (M U - U M).flatten for U in generators
Us=mons
rows=[]
for U in Us:
    # entry-wise linear constraints
    for i in range(16):
        for j in range(16):
            # (M U - U M)[i,j] = sum_k M[i,k]U[k,j] - U[i,k]M[k,j]
            row=np.zeros(256,dtype=complex)
            for k in range(16):
                row[i*16+k]+=U[k,j]      # M[i,k]
                row[k*16+j]-=U[i,k]      # M[k,j]
            rows.append(row)
Amat=np.array(rows)
# real linear system: complex rows -> [Re;Im]
Ar=np.vstack([Amat.real,Amat.imag]); sv=np.linalg.svd(Ar,compute_uv=False)
dim=int((sv<1e-8).sum())
print('phase-aware local commutant dimension (monomial Clifford):',dim)
print('  (phase-free local orbital count was 16)')
np.save('deg.npy',np.array(degs)); np.save('chars.npy',np.array(chars)); np.save('csizes.npy',sizes)
