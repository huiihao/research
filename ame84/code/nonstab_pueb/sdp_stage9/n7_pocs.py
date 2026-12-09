"""n=7 primal feasibility of the relaxation R0 by cyclic projections (POCS).

Sets: (1) affine equalities C1,C2,C3,C4,KL(j=2,3); (2) KL half-spaces
(j=0,1,4,5,6,7); (3) the PSD cone on each Wedge block.
Projections are exact; cyclic projection converges to the intersection if
nonempty.  Uses the same constraint elements as n7_dual_sdp.py.
"""
import numpy as np, itertools, time, pickle, sys
from math import factorial
from collections import Counter
t0=time.time()
with open('n7_setup.pkl','rb') as f: S=pickle.load(f)
blocks=S['blocks']; dvals=np.array([b[3] for b in blocks]); n_total=S['n_total']
with open('n7_elements.pkl','rb') as f: E=pickle.load(f)
letter_orbits=E['letter_orbits']; M0=E['M0']; M2=E['M2']; D=E['D']; C4=E['C4']
n=len(blocks)
mvals=[b[2] for b in blocks]
offsets=np.zeros(n+1,dtype=np.int64)
for i in range(n): offsets[i+1]=offsets[i]+mvals[i]*mvals[i]
N=int(offsets[-1]); print('N=%d blocks=%d t=%.0f'%(N,n,time.time()-t0),flush=True)
def flat(bl):
    return np.concatenate([bl[i].ravel() for i in range(n)])
def unflat(x):
    return [x[offsets[i]:offsets[i+1]].reshape(mvals[i],mvals[i]) for i in range(n)]
def blk_sum(aa,bb): return [aa[i]-bb[i] for i in range(n)]
def blk_scale(aa,c): return [c*aa[i] for i in range(n)]
# rows: (element blocks, rhs, kind)
rows=[]
def wt(combo): return n_total-sum(1 for c in combo if c==0)
rows.append((D[0],1.0,'eq'))   # C0: Gamma_{00}=1
for oi,(combo,size) in enumerate(letter_orbits):
    rows.append((blk_sum(M0[oi],D[oi]),0.0,'eq'))
for oi,(combo,size) in enumerate(letter_orbits):
    rows.append((blk_sum(M2[oi],blk_scale(D[oi],4096.0)),0.0,'eq'))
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
# build real-pair rows (Hermitian parts)
Eq=[]; Beq=[]; In=[]; Bin=[]
for M,rhs,kind in rows:
    # unweighted pairing: variable is X'_rho = d_rho X_rho (PSD preserved)
    Hre=[(M[i]+M[i].conj().T)/2 for i in range(n)]
    h=flat([Hre[i].conj() for i in range(n)])
    if kind=='eq':
        Eq.append(h); Beq.append(rhs)
        Him=[(M[i]-M[i].conj().T)/(2j) for i in range(n)]
        if sum(np.linalg.norm(H) for H in Him)>1e-12:
            Eq.append(flat([Him[i].conj() for i in range(n)])); Beq.append(0.0)
    else:
        In.append(h); Bin.append(rhs)
Eq=np.array(Eq); Beq=np.array(Beq); In=np.array(In); Bin=np.array(Bin)
# normalize rows, dropping trivial (zero) rows
nE=np.linalg.norm(Eq,axis=1); keep=nE>1e-10
print('dropping %d zero eq rows'%int(np.sum(~keep)),flush=True)
Eq=Eq[keep]; Beq=Beq[keep]; nE=nE[keep]; Eq/=nE[:,None]; Beq/=nE
nI=np.linalg.norm(In,axis=1); keepI=nI>1e-10
In=In[keepI]; Bin=Bin[keepI]; nI=nI[keepI]; In/=nI[:,None]; Bin/=nI
print('row norms finite:',np.all(np.isfinite(Eq)),np.all(np.isfinite(In)),flush=True)
print('eq rows %d, ineq rows %d; t=%.0f'%(Eq.shape[0],In.shape[0],time.time()-t0),flush=True)
Gram=Eq@Eq.conj().T
Ginv=np.linalg.pinv(Gram,rcond=1e-10)
print('Gram cond %.2e'%np.linalg.cond(Gram),flush=True)
def proj_aff(x):
    r=Eq@x-Beq
    return x-Eq.conj().T@(Ginv@r)
def proj_ineq(x):
    for k in range(In.shape[0]):
        val=float(np.real(In[k]@x))
        if val<Bin[k]:
            x=x+(Bin[k]-val)*In[k].conj()
    return x
def proj_psd(x):
    bl=unflat(x)
    out=[]
    for B in bl:
        B=(B+B.conj().T)/2
        w,V=np.linalg.eigh(B)
        w=np.maximum(w,0.0)
        out.append((V*w)@V.conj().T)
    return flat(out)
x=np.zeros(N,dtype=complex)
best=None
it=0
t1=time.time()
while it<3000:
    x=proj_aff(x)
    x=proj_ineq(x)
    x=proj_psd(x)
    it+=1
    if it%10==0:
        req=np.max(np.abs(Eq@x-Beq))
        rineq=max(0.0,float(np.max(Bin-In@x)))
        bl=unflat(x); mineig=min(float(np.min(np.linalg.eigvalsh((B+B.conj().T)/2))) for B in bl)
        if it%100==0:
            print('it %d eq %.3e ineq %.3e mineig %.3e  t=%.0f'%(it,req,rineq,mineig,time.time()-t1),flush=True)
        if req<1e-6 and rineq<1e-6 and mineig>-1e-7:
            print('FEASIBLE at it %d: eq %.2e ineq %.2e mineig %.2e'%(it,req,rineq,mineig),flush=True)
            np.save('n7_pocs_solution.npy',x)
            sys.exit(0)
print('not converged after %d iterations; eq %.2e ineq %.2e mineig %.2e'%(it,req,rineq,mineig))
np.save('n7_pocs_partial.npy',x)
