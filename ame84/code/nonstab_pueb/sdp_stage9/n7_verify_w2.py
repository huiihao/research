"""Independent verification of the R1+W1+W2cheap point (if feasible).

Checks: Hermiticity, PSD, support; raw weight-1 and weight-2(cheap) orbit
coefficients; raw R1 equality residuals; KL inequality signs.
"""
import numpy as np, pickle, time, sys, os
from math import factorial
t0=time.time()
with open('n7_setup.pkl','rb') as f: S=pickle.load(f)
blocks=S['blocks']; n_total=S['n_total']
with open('n7_elements.pkl','rb') as f: E=pickle.load(f)
letter_orbits=E['letter_orbits']; M0=E['M0']; M2=E['M2']; D=E['D']; C4=E['C4']
with open('n7_pint.pkl','rb') as f: Praw=pickle.load(f)['Pint']
n=len(blocks); mvals=[b[2] for b in blocks]
off=np.zeros(n+1,dtype=np.int64)
for i in range(n): off[i+1]=off[i]+mvals[i]*mvals[i]
N=int(off[-1])
def flat(bl): return np.concatenate([b.ravel() for b in bl])
def unflat(x): return [x[off[i]:off[i+1]].reshape(mvals[i],mvals[i]) for i in range(n)]
def bs(a,b): return [a[i]-b[i] for i in range(n)]
def bsc(a,c): return [c*a[i] for i in range(n)]
def wt(c): return n_total-sum(1 for x0 in c if x0==0)
x=np.load(os.environ.get('W2_SOL','n7_w2_gram_solution.npy'))
bl=unflat(x)
herm=max(np.linalg.norm(B-B.conj().T) for B in bl)
mineig=min(float(np.min(np.linalg.eigvalsh((B+B.conj().T)/2))) for B in bl)
sup=np.sqrt(sum(np.linalg.norm(Praw[i]@bl[i])**2 for i in range(n))/sum(np.linalg.norm(bl[i])**2 for i in range(n)))
print('Hermiticity %.2e  min eig %.2e  support %.2e'%(herm,mineig,sup),flush=True)
# raw orbit coefficients
for name,f in (('W1','n7_w1_orbits.npy'),('W2cheap','n7_w2_cheap_orbits.npy')):
    H=np.load(f,mmap_mode='r'); mxc=0.0
    for oi in range(H.shape[0]):
        h=np.array(H[oi]); n2=np.vdot(h,h).real
        if n2>0: mxc=max(mxc,abs(np.vdot(h,x))/n2)
    print('%s raw max |c_o| = %.3e'%(name,mxc),flush=True)
# raw R1 equality residuals
def pair(M):
    Hre=[(M[i]+M[i].conj().T)/2 for i in range(n)]
    h=flat([Hre[i].conj() for i in range(n)])
    return np.vdot(h,x).real
eqs=[('C0',pair(D[0]),1.0)]
for oi,(c,s) in enumerate(letter_orbits): eqs.append(('C1_%d'%oi,pair(bs(M0[oi],D[oi])),0.0))
for oi,(c,s) in enumerate(letter_orbits): eqs.append(('C2_%d'%oi,pair(bs(M2[oi],bsc(D[oi],4096.0))),0.0))
eqs.append(('C3',pair([np.eye(mvals[i],dtype=complex) for i in range(n)]),4096.0))
eqs.append(('C4',pair(C4),float(4**14//16)))
Aforms=[]
for j in range(n_total+1):
    acc=[np.zeros((mvals[i],mvals[i]),dtype=complex) for i in range(n)]
    for oi,(c,s) in enumerate(letter_orbits):
        if wt(c)==j:
            for i in range(n): acc[i]+=s*M0[oi][i]
    Aforms.append(acc)
def kraw(j,i,nt,q):
    from math import comb
    return sum(((-1)**al)*(q-1)**(j-al)*comb(i,al)*comb(nt-i,j-al) for al in range(j+1))
for j in (2,3):
    M=[sum(kraw(j,i,n_total,16)*Aforms[i][bi] for i in range(n_total+1))/4096.0 - Aforms[j][bi] for bi in range(n)]
    eqs.append(('KL_%d'%j,pair(M),0.0))
devs=[abs(v-r) for _,v,r in eqs]; rels=[d/max(1.0,abs(r)) for d,(_,v,r) in zip(devs,eqs)]
i=int(np.argmax(devs))
print('R1 equality rows %d: max abs dev %.3e at %s (rel %.2e), max rel %.3e'%(
    len(eqs),devs[i],eqs[i][0],rels[i],max(rels)),flush=True)
vals={}
for j in [0,1,4,5,6,7]:
    M=[sum(kraw(j,i,3,16)*Aforms[i][bi] for i in range(4))/4096.0 - Aforms[j][bi] for bi in range(n)]
    vals[j]=pair(M)
print('KL inequality raw values:',{j:round(v,3) for j,v in vals.items()},flush=True)
print('done t=%.0f'%(time.time()-t0))
