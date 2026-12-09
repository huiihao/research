"""Build the explicit n=4 orbit->block transform T.

Rows: all 3876 orbit multisets (combinations_with_replacement of the 16 local
types over 4 sites), in lexicographic order.
Columns: the 3876 block coordinates, in the fixed block order of
n4_blocks_test.py (each block flattened row-major).

T[i,:] is the block coordinate vector of the orbit element E_o (the sum over
distinct permutations of the local type product, exactly as block_of_orbit).

Saves n4_T.npy (3876 x 3876 complex128), n4_T_meta.npz (mvals, dvals, offsets,
counts/parts as object arrays, mults).
"""
import numpy as np, itertools, time, pickle
src=open('n4_blocks_test.py').read()
cut=src.index('tests=[(0,0,0,0)')
exec(src[:cut])
t0=time.time()
mults=list(itertools.combinations_with_replacement(range(16),4))
assert len(mults)==3876
offs=np.zeros(len(blocks)+1,dtype=np.int64)
for i,(counts,parts,mval,dval) in enumerate(blocks):
    offs[i+1]=offs[i]+mval*mval
N=int(offs[-1]); assert N==3876,(N,len(mults))
T=np.zeros((len(mults),N),dtype=complex)
for ii,mult in enumerate(mults):
    col=0
    for bi,(counts,parts,mval,dval) in enumerate(blocks):
        X=block_of_orbit(counts,parts,mult)
        assert X.shape==(mval,mval)
        T[ii,col:col+mval*mval]=X.ravel()
        col+=mval*mval
    if ii%100==0:
        print('orbit %d/%d t=%.1f s'%(ii,len(mults),time.time()-t0),flush=True)
np.save('n4_T.npy',T)
mvals=np.array([m for _,_,m,_ in blocks],dtype=np.int64)
dvals=np.array([dd for _,_,_,dd in blocks],dtype=np.int64)
counts_arr=np.array([c for c,_,_,_ in blocks],dtype=object)
parts_arr=np.array([p for _,p,_,_ in blocks],dtype=object)
np.savez('n4_T_meta.npz',mvals=mvals,dvals=dvals,offs=offs,
         counts=counts_arr,parts=parts_arr,mults=np.array(mults))
print('saved n4_T.npy',T.shape,'t=%.1f s'%(time.time()-t0))
