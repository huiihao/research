import numpy as np, itertools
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
ncls=len(classes); sizes=[len(c) for c in classes]
N=np.zeros((ncls,ncls,ncls),dtype=float)
for i in range(ncls):
    x=classes[i][0]
    for j in range(ncls):
        for y in classes[j]: N[i,j,cid[mul(x,y)]]+=1
    N[i]*= sizes[i]
c=np.zeros_like(N)
for i in range(ncls):
    for j in range(ncls):
        for k in range(ncls): c[i,j,k]=N[i,j,k]/sizes[k]
# associativity: sum_m c[i,j,m] c[m,l,k] = sum_m c[j,l,m] c[i,m,k]
err=max(abs(sum(c[i,j,m]*c[m,l,k] for m in range(ncls))-sum(c[j,l,m]*c[i,m,k] for m in range(ncls)))
        for i in range(ncls) for j in range(ncls) for k in range(ncls) for l in range(ncls))
print('associativity error:',err)
# B_i[j,k]=c[i,j,k]; eigenvector omega with eigenvalue omega_i
B=[]
for i in range(ncls):
    M=np.zeros((ncls,ncls))
    for j in range(ncls):
        for k in range(ncls): M[j,k]=c[i,j,k]
    B.append(M)
print('commutator:',max(np.linalg.norm(B[i]@B[j]-B[j]@B[i]) for i in range(ncls) for j in range(ncls)))
rng=np.random.default_rng(0); R=sum(rng.standard_normal()*M for M in B)
w,V=np.linalg.eig(R)
uniq=[]
for q in range(ncls):
    v=V[:,q]; lams=[]; ok=True
    for M in B:
        Mv=M@v; lam=(v.conj()@Mv)/(v.conj()@v); lams.append(lam)
        if np.linalg.norm(Mv-lam*v)>1e-6*np.linalg.norm(Mv)+1e-8: ok=False; break
    if ok and not any(abs(np.vdot(u,v))>0.999 for u,_ in uniq): uniq.append((v,lams))
print('common eigenvectors:',len(uniq))
chars=[]
for v,lams in uniq:
    om=np.array(lams)
    den=sum(abs(om[k])**2/sizes[k] for k in range(ncls))
    d=float(np.sqrt(len(G)/den))
    chi=np.array([d*om[k]/sizes[k] for k in range(ncls)])
    chars.append((d,chi))
chars.sort(key=lambda x:round(x[0],5))
print('degrees:',[round(d,4) for d,_ in chars])
print('sum d^2:',round(sum(d*d for d,_ in chars),6))
labels=[(aa,bb) for aa in range(4) for bb in range(4)]
def act(A,v): return ((A[0][0]*v[0]+A[0][1]*v[1])%4,(A[1][0]*v[0]+A[1][1]*v[1])%4)
cp=np.array([sum(1 for l in labels if act(cl[0],l)==l) for cl in classes])
print('perm char:',cp.astype(int))
mult=[]
for d,chi in chars:
    m=sum(sizes[k]*cp[k]*np.conj(chi[k]) for k in range(ncls))/len(G)
    mult.append((round(d,4),round(float(m.real),4)))
print('(d_i,n_i):',[x for x in mult if abs(x[1])>1e-4])
print('sum n^2:',round(sum(round(m)**2 for d,m in mult if abs(m)>1e-4),6),
      'sum n*d:',round(sum(round(m)*round(d) for d,m in mult if abs(m)>1e-4),6))
np.save('deg.npy',np.array([d for d,_ in chars])); np.save('chars.npy',np.array([chi for d,chi in chars]))
np.save('csizes.npy',np.array(sizes))
