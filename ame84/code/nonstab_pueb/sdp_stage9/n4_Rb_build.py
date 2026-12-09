"""Build the n=4 b-monomial -> block transform R_b.

The local Wedderburn basis b_mu (mu=0..15):
  0..8   : M_3 matrix units U0 E_ij U0^dag          (local block alpha=0, matrix E_ij 3x3)
  9..12  : M_2 matrix units U1a (E_ij kron I2) U1a^dag (alpha=1, matrix E_ij 2x2)
  13..15 : scalar idempotents e_s                   (alpha=2+s, matrix [[1]])

Rows: all 3876 b-multisets (combinations_with_replacement of 0..15 over 4 sites).
Columns: the 3876 block coordinates in the standard block order.

The block coordinate of the raw-sum element Sum_{distinct perms} b_{nu_perm}
is computed exactly as in block_of_orbit, using the local matrix units; a block
with counts not matching the local block labels of the multiset gets zero.

Saves n4_Rb.npy and n4_Rb_meta.npz.
"""
import numpy as np, itertools, time
src=open('n4_blocks_test.py').read()
cut=src.index('tests=[(0,0,0,0)')
exec(src[:cut])
t0=time.time()
d=np.load('n4_local.npz'); U0=d['U0']; U1a=d['U1a']; eScal=d['eScal']
# local wedge basis: matrices, local block labels, compressed local block matrices
bml=[]; alpha=[]; Mloc=[]
for i in range(3):
    for j in range(3):
        E=np.zeros((3,3),dtype=complex); E[i,j]=1
        bml.append(U0@E@U0.conj().T); alpha.append(0); Mloc.append(E)
for i in range(2):
    for j in range(2):
        E=np.zeros((2,2),dtype=complex); E[i,j]=1
        bml.append(U1a@np.kron(E,np.eye(2))@U1a.conj().T); alpha.append(1); Mloc.append(E)
for s in range(3):
    bml.append(eScal[s]); alpha.append(2+s); Mloc.append(np.array([[1.0+0j]]))
alpha=np.array(alpha)
mults=list(itertools.combinations_with_replacement(range(16),4))
assert len(mults)==3876
offs=np.zeros(len(blocks)+1,dtype=np.int64)
for i,(counts,parts,mval,dval) in enumerate(blocks):
    offs[i+1]=offs[i]+mval*mval
N=int(offs[-1]); assert N==3876
Rb=np.zeros((len(mults),N),dtype=complex)
for ii,mult in enumerate(mults):
    comp=np.zeros(5,dtype=int)
    for t in mult: comp[alpha[t]]+=1
    comp=tuple(int(x) for x in comp)
    perms=list(distinct_perms(mult))
    for bi,(counts,parts,mval,dval) in enumerate(blocks):
        if counts!=comp:
            continue
        cls=site_class(counts)
        sites_by_class={a:[s for s in range(4) if cls[s]==a] for a in range(5)}
        acc=None
        for perm in perms:
            Y=None; ok=True
            for a in range(5):
                sites=sites_by_class[a]
                if not sites: continue
                if any(alpha[perm[s]]!=a for s in sites): ok=False; break
                Q=young_basis(parts[a],nn[a]) if sum(parts[a])>0 else np.ones((1,1))
                M=np.ones((1,1),dtype=complex)
                for s in sites: M=np.kron(M,Mloc[perm[s]])
                Z=Q.conj().T@M@Q
                Y=Z if Y is None else np.kron(Y,Z)
            if ok:
                acc=Y if acc is None else acc+Y
        if acc is not None:
            Rb[ii,offs[bi]:offs[bi+1]]=acc.ravel()
    if ii%100==0:
        print('b-mult %d/%d t=%.1f s'%(ii,len(mults),time.time()-t0),flush=True)
np.save('n4_Rb.npy',Rb)
mvals=np.array([m for _,_,m,_ in blocks],dtype=np.int64)
np.savez('n4_Rb_meta.npz',mvals=mvals,offs=offs,alpha=alpha,
         mults=np.array(mults))
print('saved n4_Rb.npy',Rb.shape,'t=%.1f s'%(time.time()-t0))
