"""Independent verification and refinement of the n=7 R0 feasible point.

Checks the raw (unnormalized) constraint residuals, Hermiticity, PSD, and the
consistency of the equalities (Gram spectrum).  Then runs extra POCS cycles
starting from the saved point to refine it.
"""
import numpy as np, itertools, time, pickle, sys
from math import factorial
t0=time.time()
with open('n7_setup.pkl','rb') as f: S=pickle.load(f)
blocks=S['blocks']; dvals=np.array([b[3] for b in blocks]); n_total=S['n_total']
with open('n7_elements.pkl','rb') as f: E=pickle.load(f)
letter_orbits=E['letter_orbits']; M0=E['M0']; M2=E['M2']; D=E['D']; C4=E['C4']
n=len(blocks); mvals=[b[2] for b in blocks]
offsets=np.zeros(n+1,dtype=np.int64)
for i in range(n): offsets[i+1]=offsets[i]+mvals[i]*mvals[i]
N=int(offsets[-1])
def flat(bl): return np.concatenate([bl[i].ravel() for i in range(n)])
def unflat(x): return [x[offsets[i]:offsets[i+1]].reshape(mvals[i],mvals[i]) for i in range(n)]
def blk_sum(aa,bb): return [aa[i]-bb[i] for i in range(n)]
def blk_scale(aa,c): return [c*aa[i] for i in range(n)]
def wt(combo): return n_total-sum(1 for c in combo if c==0)
rows=[]
rows.append((D[0],1.0,'eq'))
for oi,(combo,size) in enumerate(letter_orbits): rows.append((blk_sum(M0[oi],D[oi]),0.0,'eq'))
for oi,(combo,size) in enumerate(letter_orbits): rows.append((blk_sum(M2[oi],blk_scale(D[oi],4096.0)),0.0,'eq'))
Aforms=[]
for j in range(n_total+1):
    acc=[np.zeros((mvals[i],mvals[i]),dtype=complex) for i in range(n)]
    for oi,(combo,size) in enumerate(letter_orbits):
        if wt(combo)==j:
            for i in range(n): acc[i]+=size*M0[oi][i]
    Aforms.append(acc)
def kraw(j,i,nt,q):
    from math import comb
    return sum(((-1)**al)*(q-1)**(j-al)*comb(i,al)*comb(nt-i,j-al) for al in range(j+1))
for j in range(n_total+1):
    M=[sum(kraw(j,i,n_total,16)*Aforms[i][bi] for i in range(n_total+1))/4096.0 - Aforms[j][bi] for bi in range(n)]
    rows.append((M,0.0,'eq' if 1<j<4 else 'ineq'))
Iblocks=[np.eye(mvals[i],dtype=complex) for i in range(n)]
rows.append((Iblocks,4096.0,'eq'))
rows.append((C4,float(4**14//16),'eq'))
Raw=[]; Rawb=[]; Inr=[]; Inb=[]
for M,rhs,kind in rows:
    Hre=[(M[i]+M[i].conj().T)/2 for i in range(n)]
    h=flat([Hre[i].conj() for i in range(n)])
    if kind=='eq':
        Raw.append(h); Rawb.append(rhs)
        Him=[(M[i]-M[i].conj().T)/(2j) for i in range(n)]
        if sum(np.linalg.norm(H) for H in Him)>1e-12:
            Raw.append(flat([Him[i].conj() for i in range(n)])); Rawb.append(0.0)
    else:
        Inr.append(h); Inb.append(rhs)
Raw=np.array(Raw); Rawb=np.array(Rawb); Inr=np.array(Inr); Inb=np.array(Inb)
# drop zero rows for the normalized system
nrm=np.linalg.norm(Raw,axis=1); keep=nrm>1e-10
Raw=Raw[keep]; Rawb=Rawb[keep]; nrm=nrm[keep]
Eq=Raw/nrm[:,None]; Beq=Rawb/nrm
nI=np.linalg.norm(Inr,axis=1); keepI=nI>1e-10
Inr=Inr[keepI]; Inb=Inb[keepI]; nI=nI[keepI]
Inr_n=Inr/nI[:,None]; Inb_n=Inb/nI
print('rows: %d eq, %d ineq'%(Eq.shape[0],Inr_n.shape[0]),flush=True)
x=np.load('n7_pocs_solution.npy')
bl=unflat(x)
herm=max(np.linalg.norm(B-B.conj().T) for B in bl)
mineig=min(float(np.min(np.linalg.eigvalsh((B+B.conj().T)/2))) for B in bl)
print('Hermiticity max dev %.2e ; min eigenvalue %.2e'%(herm,mineig),flush=True)
print('raw eq residual max abs %.3e  (rhs max %.3e)'%(np.max(np.abs(Raw@x-Rawb)),np.max(np.abs(Rawb))),flush=True)
rel=np.abs(Raw@x-Rawb)/np.maximum(1.0,np.abs(Rawb))
print('raw eq residual max rel %.3e ; violations %d'%(np.max(rel),int(np.sum(rel>1e-5))),flush=True)
print('normalized eq residual max %.3e'%np.max(np.abs(Eq@x-Beq)),flush=True)
vineq=Inr@x-Inb
print('raw ineq min %.3e (violations %d)'%(np.min(vineq.real),int(np.sum(vineq.real<-1e-8))),flush=True)
# Gram spectrum and consistency
Gram=Eq@Eq.conj().T
w,V=np.linalg.eigh(Gram)
print('Gram eigenvalues min/max %.3e %.3e'%(w[0],w[-1]),flush=True)
c=V.conj().T@Beq
small=w<w[-1]*1e-12
print('near-null directions: %d ; |c| there max %.3e'%(int(np.sum(small)),np.max(np.abs(c[small])) if np.any(small) else 0.0),flush=True)
# refinement: extra POCS cycles from x
Ginv=np.linalg.pinv(Gram,rcond=1e-10)
def proj_aff(x):
    r=Eq@x-Beq
    return x-Eq.conj().T@(Ginv@r)
def proj_ineq(x):
    for k in range(Inr_n.shape[0]):
        val=float(np.real(Inr_n[k]@x))
        if val<Inb_n[k]: x=x+(Inb_n[k]-val)*Inr_n[k].conj()
    return x
def proj_psd(x):
    out=[]
    for B in unflat(x):
        B=(B+B.conj().T)/2
        wq,Vq=np.linalg.eigh(B); wq=np.maximum(wq,0.0)
        out.append((Vq*wq)@Vq.conj().T)
    return flat(out)
for it in range(300):
    x=proj_aff(x); x=proj_ineq(x); x=proj_psd(x)
    if it%50==0:
        r=np.max(np.abs(Eq@x-Beq)); bl=unflat(x)
        mi=min(float(np.min(np.linalg.eigvalsh((B+B.conj().T)/2))) for B in bl)
        print('refine it %d: norm eq %.3e mineig %.3e'%(it,r,mi),flush=True)
np.save('n7_pocs_solution_refined.npy',x)
bl=unflat(x)
print('refined: herm %.2e mineig %.2e raw eq %.3e norm eq %.3e'%(
    max(np.linalg.norm(B-B.conj().T) for B in bl),
    min(float(np.min(np.linalg.eigvalsh((B+B.conj().T)/2))) for B in bl),
    np.max(np.abs(Raw@x-Rawb)),np.max(np.abs(Eq@x-Beq))),flush=True)
print('saved n7_pocs_solution_refined.npy; t=%.0f'%(time.time()-t0))
