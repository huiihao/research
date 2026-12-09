"""Stage 7: structure of the 64-element local monomial group H~ and its module."""
import numpy as np, itertools, math
from collections import Counter
X4=np.array([[1 if (a+1)%4==b else 0 for b in range(4)] for a in range(4)],dtype=complex)
Z4=np.diag([1,1j,-1,-1j]).astype(complex)
labels=[(a,b) for a in range(4) for b in range(4)]
Pm={(a,b):np.linalg.matrix_power(X4,a)@np.linalg.matrix_power(Z4,b) for a,b in labels}
def monomial(U):
    M=np.zeros((16,16),dtype=complex)
    for ia,lab in enumerate(labels):
        C=U@Pm[lab]@U.conj().T; best=None
        for ib,lab2 in enumerate(labels):
            cc=np.trace(Pm[lab2].conj().T@C)/4; d=np.linalg.norm(C-cc*Pm[lab2])
            if best is None or d<best[0]: best=(d,ib,cc)
        M[best[1],ia]=best[2]
    return M
w4=1j; F=np.array([[w4**(a*b) for b in range(4)] for a in range(4)],dtype=complex)/2
mons=[monomial(U) for U in [F,Z4,X4]]
def keym(M): return tuple((round(z.real,8),round(z.imag,8)) for z in M.ravel())
group={keym(np.eye(16,dtype=complex)):np.eye(16,dtype=complex)}; frontier=[np.eye(16,dtype=complex)]
while frontier:
    new=[]
    for A in frontier:
        for B in mons:
            C=A@B; k=keym(C)
            if k not in group: group[k]=C; new.append(C)
    frontier=new
Gs=list(group.values()); n=len(Gs)
print('|H~| =',n)
# element orders
def order(M):
    A=M.copy()
    for k in range(1,20):
        if np.linalg.norm(A-np.eye(16))<1e-6: return k
        A=A@M
    return None
print('element order distribution:',Counter(order(M) for M in Gs))
# conjugacy classes (matrix conjugation; the group is a matrix group)
seen=set(); classes=[]
for M in Gs:
    k=keym(M)
    if k in seen: continue
    cl=set()
    for A in Gs:
        Ai=np.linalg.inv(A)
        cl.add(keym(A@M@Ai))
    seen|=cl; classes.append(sorted(cl))
print('number of conjugacy classes:',len(classes),'sizes',[len(c) for c in classes])
# character table via Burnside (reuse: elements as index keys)
idx={keym(M):i for i,M in enumerate(Gs)}
cid={}
for i,cl in enumerate(classes):
    for k in cl: cid[k]=i
sizes=np.array([len(c) for c in classes]); ncls=len(classes)
def mulk(k1,k2):
    M1=Gs[idx[k1]]; M2=Gs[idx[k2]]; return keym(M1@M2)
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
order_irr=sorted(range(len(chars)),key=lambda q:degs[q])
chars=[chars[q] for q in order_irr]; degs=[degs[q] for q in order_irr]
print('irrep degrees:',degs,' sum d^2:',round(sum(d*d for d in degs),6))
# local character of C^16: chi(h)=Tr M_h
chi_loc=np.array([np.trace(Gs[idx[cl[0]]]) for cl in classes])
mult=[]
for q,chi in enumerate(chars):
    m=sum(sizes[k]*chi_loc[k]*np.conj(chi[k]) for k in range(ncls))/n
    if abs(m)>1e-6: mult.append((degs[q],round(float(m.real),4)))
print('C^16 decomposition under H~ (d,n):',mult)
print('checks sum n^2=',sum(round(m)**2 for d,m in mult),' sum n*d=',sum(round(m)*round(d) for d,m in mult))
np.save('h_deg.npy',np.array(degs)); np.save('h_chars.npy',np.array([ch.real for ch in chars])); np.save('h_sizes.npy',sizes)
