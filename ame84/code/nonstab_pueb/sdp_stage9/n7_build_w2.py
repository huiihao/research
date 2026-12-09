"""Build the extended R1+W1+W2cheap system: append the 432 cheap weight-2
orbit Hermitian rows to the normalized W1 rows file and recompute the Gram.

Artifacts: n7_w2_rows.dat (~4.5 GB), n7_w2_b.npy, n7_w2_G.npy,
n7_w2_Ginv.npy; the inequality rows are copied to n7_w2_ineq.npz.
"""
import numpy as np, pickle, time, shutil, os, sys
from math import factorial
t0=time.time()
with open('n7_setup.pkl','rb') as f: S=pickle.load(f)
blocks=S['blocks']; n=len(blocks); mvals=[b[2] for b in blocks]
off=np.zeros(n+1,dtype=np.int64)
for i in range(n): off[i+1]=off[i]+mvals[i]*mvals[i]
N=int(off[-1])
def flat(bl): return np.concatenate([b.ravel() for b in bl])
def unflat(x): return [x[off[i]:off[i+1]].reshape(mvals[i],mvals[i]) for i in range(n)]
b1=np.load('n7_w1_b.npy'); M1=b1.shape[0]
print('W1 rows',M1,flush=True)
shutil.copyfile('n7_w1_rows.dat','n7_w2_rows.dat')
shutil.copyfile('n7_w1_ineq.npz','n7_w2_ineq.npz')
H2=np.load('n7_w2_cheap_orbits.npy',mmap_mode='r')
print('W2 orbits',H2.shape,flush=True)
b2=[]
with open('n7_w2_rows.dat','ab') as f:
    for oi in range(H2.shape[0]):
        Eo=unflat(np.conj(np.array(H2[oi])))
        Hre=[(Eo[i]+Eo[i].conj().T)/2 for i in range(n)]
        g=flat([Hre[i].conj() for i in range(n)])
        nrm=np.linalg.norm(g)
        if nrm>1e-12:
            f.write((g/nrm).tobytes()); b2.append(0.0)
        Him=[(Eo[i]-Eo[i].conj().T)/(2j) for i in range(n)]
        gi=flat([Him[i].conj() for i in range(n)])
        nrmi=np.linalg.norm(gi)
        if nrmi>1e-12:
            f.write((gi/nrmi).tobytes()); b2.append(0.0)
        if oi%50==0: print('orbit',oi,'rows so far',M1+len(b2),'t=%.0f'%(time.time()-t0),flush=True)
M=M1+len(b2)
bb=np.concatenate([b1,np.zeros(len(b2))])
np.save('n7_w2_b.npy',bb)
print('total rows M=%d; computing Gram'%M,flush=True)
Eq=np.memmap('n7_w2_rows.dat',dtype=np.complex128,mode='r',shape=(M,N))
G=np.empty((M,M),dtype=complex)
B=32
for i0 in range(0,M,B):
    A=np.array(Eq[i0:min(i0+B,M)])
    for j0 in range(0,M,B):
        Bb=np.array(Eq[j0:min(j0+B,M)])
        G[i0:i0+A.shape[0],j0:j0+Bb.shape[0]]=A@Bb.conj().T
    if i0%160==0: print('Gram block',i0,'t=%.0f'%(time.time()-t0),flush=True)
G=(G+G.conj().T)/2
Ginv=np.linalg.pinv(G,rcond=1e-10)
np.save('n7_w2_G.npy',G); np.save('n7_w2_Ginv.npy',Ginv)
print('Gram cond %.2e; done t=%.0f'%(np.linalg.cond(G),time.time()-t0),flush=True)
