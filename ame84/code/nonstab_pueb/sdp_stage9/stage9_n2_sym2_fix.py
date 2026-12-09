"""Test the orthonormal-basis Sym^2/Lambda^2 operators against the 16 failing
single orbitals of the n=2 embedding.  Reuses the local construction and the
n=2 orbital data from stage9_n2_embedding.py (imported; it runs its own test).

The suspected bug: sym2_op/alt2_op return matrix elements in the NON-orthonormal
basis b_ij = e_i (x) e_j (i<j), i.e. G M_orth, whose eigenvalues differ.  Here
the operators are represented in the orthonormal basis
  i<j: (e_i (x) e_j + e_j (x) e_i)/sqrt(2)   [Sym^2],
       (e_i (x) e_j - e_j (x) e_i)/sqrt(2)   [Lambda^2],
  i=i: e_i (x) e_i.
"""
import numpy as np
import stage9_n2_embedding as emb

def sym_basis(d, alt=False):
    vecs=[]; pairs=[]
    for i in range(d):
        for j in range(i,d):
            if alt and i==j:
                continue
            if i==j:
                v=np.zeros(d*d); v[i*d+i]=1.0
            elif alt:
                v=np.zeros(d*d); v[i*d+j]=1.0; v[j*d+i]=-1.0
                v/=np.sqrt(2.0)
            else:
                v=np.zeros(d*d); v[i*d+j]=1.0; v[j*d+i]=1.0
                v/=np.sqrt(2.0)
            vecs.append(v); pairs.append((i,j))
    return np.array(vecs).T, pairs  # columns orthonormal (alt: i<j only)

def sym2_op_orth(x,y,d,alt=False):
    Vs,pairs=sym_basis(d,alt)
    Op=0.5*(np.kron(x,y)+np.kron(y,x))
    OV=Op@Vs
    return Vs.conj().T@OV

def alt2_op_orth(x,y,d):
    return sym2_op_orth(x,y,d,alt=True)

# Re-run the per-orbital assembly for one key with the corrected ops
def blocks_for_key(key, coef=1.0):
    t,u=key
    A2=np.zeros((6,6),dtype=complex); A11=np.zeros((3,3),dtype=complex)
    B2_2=np.zeros((3,3),dtype=complex); B2_11=np.zeros((1,1),dtype=complex)
    M32=np.zeros((6,6),dtype=complex)
    M3s=[np.zeros((3,3),dtype=complex) for _ in range(3)]
    M2s=[np.zeros((2,2),dtype=complex) for _ in range(3)]
    sii=[np.zeros((1,1),dtype=complex) for _ in range(3)]
    sij=[np.zeros((1,1),dtype=complex) for _ in range(3)]
    c=coef
    x3t,y3u=emb.B3[t],emb.B3[u]
    x2t,y2u=emb.BtM2[t],emb.BtM2[u]
    lt,lu=emb.lam[t],emb.lam[u]
    if t!=u:
        fac=2.0*c
        A2+=fac*sym2_op_orth(x3t,y3u,3)
        A11+=fac*alt2_op_orth(x3t,y3u,3)
        B2_2+=fac*sym2_op_orth(x2t,y2u,2)
        B2_11+=fac*alt2_op_orth(x2t,y2u,2)
        M32+=fac*0.5*(np.kron(x3t,y2u)+np.kron(y3u,x2t))
        for i in range(3):
            M3s[i]+=fac*0.5*(x3t*lu[i]+y3u*lt[i])
            M2s[i]+=fac*0.5*(x2t*lu[i]+y2u*lt[i])
            sii[i]+=fac*lt[i]*lu[i]
        for p,(i,j) in enumerate([(0,1),(0,2),(1,2)]):
            sij[p]+=fac*0.5*(lt[i]*lu[j]+lt[j]*lu[i])
    else:
        fac=c
        A2+=fac*sym2_op_orth(x3t,x3t,3)
        A11+=fac*alt2_op_orth(x3t,x3t,3)
        B2_2+=fac*sym2_op_orth(x2t,x2t,2)
        B2_11+=fac*alt2_op_orth(x2t,x2t,2)
        M32+=fac*np.kron(x3t,x2t)
        for i in range(3):
            M3s[i]+=fac*x3t*lt[i]
            M2s[i]+=fac*x2t*lt[i]
            sii[i]+=fac*lt[i]*lt[i]
        for p,(i,j) in enumerate([(0,1),(0,2),(1,2)]):
            sij[p]+=fac*lt[i]*lt[j]
    blocks=[('S2M3_2',6,1,A2),('S2M3_11',3,1,A11),('S2M2_2',3,4,B2_2),
            ('S2M2_11',1,4,B2_11),('M3M2',6,4,M32)]
    for i in range(3): blocks.append(('M3s%d'%i,3,6,M3s[i]))
    for i in range(3): blocks.append(('M2s%d'%i,2,12,M2s[i]))
    for i in range(3): blocks.append(('sii%d'%i,1,9,sii[i]))
    for p in range(3): blocks.append(('sij%d'%p,1,18,sij[p]))
    w=[]
    for name,m,d,M in blocks:
        ev=np.linalg.eigvals(M)
        for z in ev: w.extend([z]*d)
    return np.array(w)

def actual_eigs(key):
    pairs=emb.groups[key]
    M=np.zeros((256,256))
    for (ia,ib) in pairs: M[ia,ib]+=1.0
    return np.linalg.eigvals(M)

fails=[(0,7),(0,10),(4,7),(4,10),(5,14),(6,7),(6,10),(7,7),(7,9),(7,13),(7,15),
       (8,12),(9,10),(10,10),(10,13),(10,15)]
print('orbital  max|actual - corrected-block|')
worst=0.0
for key in fails:
    if key not in emb.groups:
        continue
    wa=np.sort_complex(actual_eigs(key))
    wb=np.sort_complex(blocks_for_key(key))
    diff=float(np.max(np.abs(wa-wb)))
    worst=max(worst,diff)
    print(key,' ', '%.3e'%diff)
print('WORST:',worst)
