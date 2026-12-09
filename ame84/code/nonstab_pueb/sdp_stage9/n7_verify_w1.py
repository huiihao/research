"""Independent verification of the R1 + 364 weight-1-zera feasible point.

Rebuilds the R1 raw constraint elements and evaluates their pairings with the
saved solution; computes the raw orbit coefficients c_o of the 364
weight-1 orbits (c_o = <h_o,x>/||h_o||^2); checks Hermiticity, PSD, support.
"""
import numpy as np, itertools, time, pickle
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
def blk_sum(a,b): return [a[i]-b[i] for i in range(n)]
def blk_scale(a,c): return [c*a[i] for i in range(n)]
def wt(combo): return n_total-sum(1 for c in combo if c==0)
x=np.load('n7_w1_gram_solution.npy')
bl=unflat(x)
herm=max(np.linalg.norm(B-B.conj().T) for B in bl)
mineig=min(float(np.min(np.linalg.eigvalsh((B+B.conj().T)/2))) for B in bl)
sup=np.sqrt(sum(np.linalg.norm(Praw[i]@bl[i])**2 for i in range(n))/sum(np.linalg.norm(bl[i])**2 for i in range(n)))
print('Hermiticity %.2e  min eig %.2e  support %.2e'%(herm,mineig,sup),flush=True)
# --- raw R1 constraints ---
def pairing(M):
    Hre=[(M[i]+M[i].conj().T)/2 for i in range(n)]
    h=flat([Hre[i].conj() for i in range(n)])
    v=np.vdot(h,x).real
    Him=[(M[i]-M[i].conj().T)/(2j) for i in range(n)]
    g=flat([Him[i].conj() for i in range(n)])
    v2=np.vdot(g,x).real if np.linalg.norm(g)>1e-12 else 0.0
    return v,v2
checks=[]
# C0
v,v2=pairing(D[0]); checks.append(('C0 Gamma00',v,1.0,v2))
# C1
for oi,(combo,size) in enumerate(letter_orbits):
    v,v2=pairing(blk_sum(M0[oi],D[oi])); checks.append(('C1 '+str(oi),v,0.0,v2))
# C2
for oi,(combo,size) in enumerate(letter_orbits):
    v,v2=pairing(blk_sum(M2[oi],blk_scale(D[oi],4096.0))); checks.append(('C2 '+str(oi),v,0.0,v2))
# C3, C4
v,v2=pairing([np.eye(mvals[i],dtype=complex) for i in range(n)]); checks.append(('C3',v,4096.0,v2))
v,v2=pairing(C4); checks.append(('C4',v,float(4**14//16),v2))
# KL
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
    v,v2=pairing(M); checks.append(('KL j=%d'%j,v,0.0,v2))
maxdev=0; maxrel=0; worst=None
for tag,v,rhs,v2 in checks:
    dev=abs(v-rhs); rel=dev/max(1.0,abs(rhs))
    if dev>maxdev: maxdev=dev; worst=(tag,v,rhs,dev,rel)
    maxrel=max(maxrel,rel)
print('R1 raw checks: max abs dev %.3e (at %s)  max rel dev %.3e'%(maxdev,worst[0],maxrel),flush=True)
print('worst:',worst,flush=True)
# KL inequalities sign
for tag,v,rhs,v2 in checks:
    if tag.startswith('KL') and tag.split('=')[1] not in ('2','3'):
        if v< -1e-6: print('KL INEQ VIOLATION',tag,v,flush=True)
# --- raw orbit coefficients ---
H=np.load('n7_w1_orbits.npy',mmap_mode='r')
mxc=0.0
for oi in range(H.shape[0]):
    h=np.array(H[oi]); n2=np.vdot(h,h).real
    c=abs(np.vdot(h,x))/n2
    mxc=max(mxc,c)
print('W1 raw orbit coefficients: max |c_o| = %.3e'%mxc,flush=True)
print('done t=%.0f'%(time.time()-t0))
