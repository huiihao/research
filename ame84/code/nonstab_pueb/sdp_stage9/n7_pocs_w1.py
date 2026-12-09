"""n=7 POCS with R1 + ALL 364 difference-weight-1 pure-zero orbit constraints
c_o = 0.  (Condition A: Gamma_AB = 0 when wt(A-B) in (0,4); weight-1 orbits.)

Constraint rows: C0,C1,C2,C3,C4, KL(j=2,3 eq; others ineq), single-letter
support P_int Gamma = 0 (projection), and the 364 orbit functionals
<h_o, X'> = 0.  Starts from the verified R1 point.
"""
import numpy as np, itertools, time, pickle
from math import factorial
t0=time.time()
with open('n7_setup.pkl','rb') as f: S=pickle.load(f)
blocks=S['blocks']; dvals=np.array([b[3] for b in blocks]); n_total=S['n_total']
with open('n7_elements.pkl','rb') as f: E=pickle.load(f)
letter_orbits=E['letter_orbits']; M0=E['M0']; M2=E['M2']; D=E['D']; C4=E['C4']
with open('n7_pint.pkl','rb') as f: Praw=pickle.load(f)['Pint']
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
Eq=[]; Beq=[]; In=[]; Bin=[]
for M,rhs,kind in rows:
    Hre=[(M[i]+M[i].conj().T)/2 for i in range(n)]
    h=flat([Hre[i].conj() for i in range(n)])
    if kind=='eq':
        Eq.append(h); Beq.append(rhs)
        Him=[(M[i]-M[i].conj().T)/(2j) for i in range(n)]
        if sum(np.linalg.norm(H) for H in Him)>1e-12:
            Eq.append(flat([Him[i].conj() for i in range(n)])); Beq.append(0.0)
    else:
        In.append(h); Bin.append(rhs)
H=np.load('n7_w1_orbits.npy')
print('loaded W1 orbits',H.shape,flush=True)
Eq=np.array(Eq); Beq=np.array(Beq); In=np.array(In); Bin=np.array(Bin)
# expand each orbit functional into Hermitian real and imaginary parts
Hrows=[]
for oi in range(H.shape[0]):
    Eo=unflat(np.conj(H[oi]))   # E_o = conj(flat^{-1}(H))
    Hre=[(Eo[i]+Eo[i].conj().T)/2 for i in range(n)]
    Hrows.append(flat([Hre[i].conj() for i in range(n)]))
    Him=[(Eo[i]-Eo[i].conj().T)/(2j) for i in range(n)]
    if sum(np.linalg.norm(Hx) for Hx in Him)>1e-12:
        Hrows.append(flat([Him[i].conj() for i in range(n)]))
Hrows=np.array(Hrows)
print('orbit Hermitian rows',Hrows.shape,flush=True)
Eq=np.vstack([Eq,Hrows]); Beq=np.concatenate([Beq,np.zeros(Hrows.shape[0])])
print('total eq rows',Eq.shape,flush=True)
nE=np.linalg.norm(Eq,axis=1); keep=nE>1e-10
Eq=Eq[keep]; Beq=Beq[keep]; nE=nE[keep]; Eq/=nE[:,None]; Beq/=nE
nI=np.linalg.norm(In,axis=1); keepI=nI>1e-10
In=In[keepI]; Bin=Bin[keepI]; nI=nI[keepI]; In/=nI[:,None]; Bin/=nI
print('normalized rows: %d eq %d ineq; t=%.0f'%(Eq.shape[0],In.shape[0],time.time()-t0),flush=True)
Gram=Eq@Eq.conj().T; Ginv=np.linalg.pinv(Gram,rcond=1e-10)
print('Gram cond %.2e'%np.linalg.cond(Gram),flush=True)
def proj_aff(x):
    r=Eq@x-Beq
    return x-Eq.conj().T@(Ginv@r)
def proj_ineq(x):
    for k in range(In.shape[0]):
        val=float(np.real(In[k]@x))
        if val<Bin[k]: x=x+(Bin[k]-val)*In[k].conj()
    return x
def proj_psd(x):
    out=[]
    for B in unflat(x):
        B=(B+B.conj().T)/2
        w,V=np.linalg.eigh(B); w=np.maximum(w,0.0)
        out.append((V*w)@V.conj().T)
    return flat(out)
Pclean=[]
for i in range(n):
    P=(Praw[i]+Praw[i].conj().T)/2
    w,V=np.linalg.eigh(P)
    Pclean.append((V*(w>0.5))@V.conj().T)
def proj_supp(x):
    bl=unflat(x); out=[]
    for i in range(n):
        B=bl[i]
        out.append(B-Pclean[i]@B-B@Pclean[i]+Pclean[i]@B@Pclean[i])
    return flat(out)
x=np.load('n7_pocs_purezero_solution.npy')
nR1=len(Beq)-H.shape[0]
keepmask=keep  # not needed
def report(tag,it):
    bl=unflat(x)
    r=np.max(np.abs(Eq@x-Beq))
    vi=float(np.min((In@x-Bin).real))
    mi=min(float(np.min(np.linalg.eigvalsh((B+B.conj().T)/2))) for B in bl)
    sup=np.sqrt(sum(np.linalg.norm(Pclean[i]@bl[i])**2 for i in range(n))/sum(np.linalg.norm(bl[i])**2 for i in range(n)))
    # absolute orbit violations (unnormalized)
    ov=np.max(np.abs(H@x))
    print('%s it %d: eq %.2e ineq %.2e mineig %.2e supp %.2e max|c_o| %.2e'%(tag,it,r,vi,mi,sup,ov),flush=True)
    return r,vi,mi,sup,ov
report('start',0)
for it in range(1,3001):
    x=proj_aff(x); x=proj_ineq(x); x=proj_psd(x); x=proj_supp(x)
    if it%20==0:
        r,vi,mi,sup,ov=report('',it)
        if r<1e-7 and vi>-1e-8 and mi>-1e-7:
            print('R1+W1 FEASIBLE at it %d'%it,flush=True)
            np.save('n7_pocs_w1_solution.npy',x)
            break
else:
    print('not converged; saved partial',flush=True)
    np.save('n7_pocs_w1_partial.npy',x)
print('t=%.0f'%(time.time()-t0))
