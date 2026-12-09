"""Stage 5: Sp(2,Z4) conjugacy classes, character table, local module decompositions."""
import numpy as np, itertools
from collections import Counter, defaultdict
from fractions import Fraction

def det(A): return (A[0][0]*A[1][1]-A[0][1]*A[1][0])%4
def mul(A,B): return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(2))%4 for j in range(2)) for i in range(2))
def inv(A):
    d=det(A)%4; d=d if d in (1,3) else None
    assert d is not None
    di={1:1,3:3}[d]  # inverse of a unit mod 4
    adj=((A[1][1], (-A[0][1])%4),((-A[1][0])%4, A[0][0]))
    return tuple(tuple((di*adj[i][j])%4 for j in range(2)) for i in range(2))
J=((0,1),(3,0))
def is_sp(A):
    AT=tuple(zip(*A)); return mul(mul(AT,J),A)==tuple(tuple(x%4 for x in r) for r in J)
gl=[]
for a,b,c,d in itertools.product(range(4),repeat=4):
    A=((a,b),(c,d))
    if det(A)%2==1: gl.append(A)
G=[A for A in gl if is_sp(A)]
print('|Sp(2,Z4)| =',len(G))
# conjugacy classes
seen=set(); classes=[]
for g in G:
    if g in seen: continue
    cl=set(mul(mul(h,g),inv(h)) for h in G)
    seen|=cl; classes.append(sorted(cl))
print('number of conjugacy classes:',len(classes))
print('class sizes:',[len(c) for c in classes])
# class index
cid={}
for i,cl in enumerate(classes):
    for g in cl: cid[g]=i
# class multiplication constants a_ijk: C_i C_j = sum_k a_ijk C_k
ncls=len(classes)
a=np.zeros((ncls,ncls,ncls),dtype=int)
for i in range(ncls):
    x=classes[i][0]
    for j in range(ncls):
        for y in classes[j]:
            a[i,j,cid[mul(x,y)]]+=1
        # normalize by? a_ijk = number of y in C_j with x*y in C_k
# Burnside: omega_i(C_j) common eigenvectors of matrices (M_j)_{l k}=a[j,l,k]
Ms=[]
for j in range(ncls):
    M=np.zeros((ncls,ncls))
    for l in range(ncls):
        for k in range(ncls): M[l,k]=len(classes[j])*a[j,l,k]
    Ms.append(M)
# random combination (generic, commuting) -> common eigenbasis
rng=np.random.default_rng(0)
R=sum(rng.standard_normal()*M for M in Ms)
w,V=np.linalg.eig(R)
uniq=[]
for q in range(ncls):
    v=V[:,q]
    lams=[]
    ok=True
    for M in Ms:
        Mv=M@v; lam=(v.conj()@Mv)/(v.conj()@v); lams.append(lam)
        if np.linalg.norm(Mv-lam*v)>1e-6*np.linalg.norm(Mv)+1e-8: ok=False; break
    if ok:
        if not any(abs(np.vdot(u,v))>0.999 for u,_ in uniq): uniq.append((v,lams))
print('distinct common eigenvectors:',len(uniq))
# normalise to characters
chars=[]
for v,lams in uniq:
    omega=np.array(lams)
    den=sum(abs(omega[k])**2/len(classes[k]) for k in range(ncls))
    d=float(np.sqrt(len(G)/den))
    chi=np.array([d*omega[k]/len(classes[k]) for k in range(ncls)])
    chars.append((d,chi))
chars.sort(key=lambda x:x[0])
print('irrep degrees:',[round(d,6) for d,_ in chars])
# orthogonality check
for (d1,c1) in chars:
    for (d2,c2) in chars:
        ip=sum(len(classes[k])*c1[k]*np.conj(c2[k]) for k in range(ncls))/len(G)
        # print only if not orthogonal
        if abs(ip)>1e-6 and not (abs(d1-d2)<1e-9): print('  nonorth',d1,d2,ip)
# permutation character on 16 labels
labels=[(aa,bb) for aa in range(4) for bb in range(4)]
def act(A,v): return ((A[0][0]*v[0]+A[0][1]*v[1])%4,(A[1][0]*v[0]+A[1][1]*v[1])%4)
chi_perm=np.zeros(ncls)
for i,cl in enumerate(classes):
    S=cl[0]; chi_perm[i]=sum(1 for l in labels if act(S,l)==l)
print('permutation character values:',chi_perm)
mult=[]
for (d,chi) in chars:
    m=sum(len(classes[k])*chi_perm[k]*np.conj(chi[k]) for k in range(ncls))/len(G)
    mult.append((round(d,6),round(float(m.real),6)))
print('multiplicities (d_i, n_i):',[x for x in mult if abs(x[1])>1e-6])
print('checks: sum n^2=',sum(round(m)**2 for d,m in mult if abs(m)>1e-6),
      ' sum n*d=',sum(round(m)*round(d) for d,m in mult if abs(m)>1e-6))
np.save('classes_sizes.npy',np.array([len(c) for c in classes]))
np.save('char_table.npy',np.array([c for d,c in chars]))
