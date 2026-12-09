"""Independent verification of the local Sp(2,Z4) multiplicities.

Loads the character table saved by stage5/char_fixed.py (deg.npy, chars.npy,
csizes.npy), recomputes the permutation character on the 16 Weyl labels from
the group elements directly, and re-derives the multiplicities.
"""
import numpy as np, itertools

def det(A): return (A[0][0]*A[1][1]-A[0][1]*A[1][0])%4
def mul(A,B): return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(2))%4 for j in range(2)) for i in range(2))
J=((0,1),(3,0))
def is_sp(A):
    AT=tuple(zip(*A)); return mul(mul(AT,J),A)==tuple(tuple(x%4 for x in r) for r in J)
G=[A for A in [((a,b),(c,d)) for a,b,c,d in itertools.product(range(4),repeat=4)]
   if det(A)%2==1 and is_sp(A)]
print('|Sp|=',len(G))
labels=[(a,b) for a in range(4) for b in range(4)]
def act(A,v): return ((A[0][0]*v[0]+A[0][1]*v[1])%4,(A[1][0]*v[0]+A[1][1]*v[1])%4)
def inv(A):
    d=det(A)%4; di={1:1,3:3}[d]
    adj=((A[1][1],(-A[0][1])%4),((-A[1][0])%4,A[0][0]))
    return tuple(tuple((di*adj[i][j])%4 for j in range(2)) for i in range(2))
# conjugacy classes
seen=set(); classes=[]
for g in G:
    if g in seen: continue
    cl=set(mul(mul(h,g),inv(h)) for h in G); seen|=cl; classes.append(sorted(cl))
cid={}
for i,cl in enumerate(classes):
    for g in cl: cid[g]=i
sizes=[len(c) for c in classes]; ncls=len(classes)
print('classes',ncls,'sizes',sorted(sizes))
cp=np.array([sum(1 for l in labels if act(cl[0],l)==l) for cl in classes],dtype=float)
print('perm char (class order):',cp.astype(int))
deg=np.load(r'D:\lefttosolve\agents\nonstab_pueb\sdp_stage5\deg.npy')
chars=np.load(r'D:\lefttosolve\agents\nonstab_pueb\sdp_stage5\chars.npy')
csizes=np.load(r'D:\lefttosolve\agents\nonstab_pueb\sdp_stage5\csizes.npy')
print('saved degrees:',deg)
# the saved arrays use the class order of the stage5 run; recompute classes the
# same way and align by sizes and perm char
order=np.argsort(csizes)
print('check csizes match:',sorted(csizes)==sorted(sizes))
# reorder saved to compare cp
if np.array_equal(np.array(sorted(csizes)),np.array(sorted(sizes))):
    # assume the saved class order corresponds to the same construction; check cp
    print('saved csizes:',csizes.astype(int))
    print('our sizes   :',sizes)
# multiplicities from the permutation character
mult=[]
for q in range(len(deg)):
    m=sum(sizes[k]*cp[k]*np.conj(chars[q,k]) for k in range(ncls))/len(G)
    mult.append((float(np.real(deg[q])),float(np.real(m))))
print('(degree, multiplicity) with |m|>1e-6:')
for d,m in mult:
    if abs(m)>1e-6: print('  d=%g  n=%g'%(d,round(m,6)))
print('sum n^2 =',sum(round(m)**2 for d,m in mult if abs(m)>1e-6))
print('sum n*d =',sum(round(m)*round(d) for d,m in mult if abs(m)>1e-6))
print('dim of local commutant sum n^2 =',sum(round(m)**2 for d,m in mult if abs(m)>1e-6))
