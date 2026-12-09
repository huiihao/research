"""Stage 7: wreath-product block multiplicities m_(lambda,rho).

W = C^16 as an H~-module is multiplicity-free: 1a+1b+2a+4a+4b+4c.
Schur-Weyl for H~ wr S7:  V = W^{otimes 7} = sum_lambda Specht_lambda (x) S_lambda(W),
with m_(lambda,rho) = multiplicity of the H~-irrep rho in S_lambda(W).
Then sum m^2 = commutant dimension (792 expected).
"""
import numpy as np, itertools, math, sys
sys.path.insert(0,'.')
exec(open('stage7_hgroup.py').read().split("print('|H~|")[0])  # reuse group construction
# rebuild classes/characters (copy of stage7_hgroup logic)
def keym(M):
    return tuple((round(z.real,8),round(z.imag,8)) for z in M.ravel())
Gs=list(group.values()); n=len(Gs)
seen=set(); classes=[]
for M in Gs:
    k=keym(M)
    if k in seen: continue
    cl=set()
    for A in Gs:
        cl.add(keym(A@M@np.linalg.inv(A)))
    seen|=cl; classes.append(sorted(cl))
idx={keym(M):i for i,M in enumerate(Gs)}
cid={}
for i,cl in enumerate(classes):
    for k in cl: cid[k]=i
sizes=np.array([len(c) for c in classes]); ncls=len(classes)
def mulk(k1,k2): return keym(Gs[idx[k1]]@Gs[idx[k2]])
N=np.zeros((ncls,ncls,ncls))
for i in range(ncls):
    x=classes[i][0]
    for j in range(ncls):
        for y in classes[j]: N[i,j,cid[mulk(x,y)]]+=1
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
    d=float(np.sqrt(n/den)); chi=np.array([d*om[k]/sizes[k] for k in range(ncls)])
    chars.append(chi); degs.append(round(d,6))
order_irr=sorted(range(len(chars)),key=lambda q:degs[q]); chars=[chars[q] for q in order_irr]; degs=[degs[q] for q in order_irr]
print('H~ degrees:',degs)
# partitions of 7
def parts(n,maxp=None):
    if maxp is None: maxp=n
    if n==0: yield (); return
    for f in range(min(n,maxp),0,-1):
        for rest in parts(n-f,f): yield (f,)+rest
def schur(lam,x):
    L=sum(lam); h=[0]*(L+1); h[0]=1
    for xi in x:
        new=[0]*(L+1)
        for k in range(L+1):
            new[k]=h[k]+(xi*new[k-1] if k>0 else 0)
        h=new
    l=len(lam); Mm=np.zeros((l,l),dtype=complex)
    for i in range(l):
        for j in range(l):
            k=lam[i]-i+j
            Mm[i,j]=h[k] if 0<=k<=L else 0
    return np.linalg.det(Mm)
# class reps and eigenvalues
reps=[Gs[idx[cl[0]]] for cl in classes]
schur_vals={}
for lam in parts(7):
    vals=[]
    for M in reps:
        x=np.linalg.eigvals(M)
        vals.append(schur(lam,x))
    schur_vals[lam]=np.array(vals)
# multiplicities m_(lam,rho)
blocks=[]
for lam in parts(7):
    for q,chi in enumerate(chars):
        m=sum(sizes[k]*schur_vals[lam][k]*np.conj(chi[k]) for k in range(ncls))/n
        if abs(m)>1e-5:
            blocks.append((lam,degs[q],round(float(m.real),6)))
print('blocks (lambda, local irrep degree, multiplicity):')
for b in blocks: print('  ',b)
tot=sum(m*m for lam,d,m in blocks)
print('sum m^2 =',round(tot,6),'(expected 792)')
print('largest block m_max =',max(m for lam,d,m in blocks))
print('trivial block (lambda=(7), d=1):',[b for b in blocks if b[0]==(7,) and b[1]==1.0])
print('number of nonzero blocks:',len(blocks))
np.save('blocks.npy',np.array([(sum(lam),d,m) for lam,d,m in blocks]))
