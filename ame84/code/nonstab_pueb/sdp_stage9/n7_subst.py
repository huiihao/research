"""Vectorized linear polynomial substitution for Sym^7(C^16).

Reproduces the validated slow elementary-map substitution:
  x_i -> x_i + c x_j  (shears), x_i -> d x_i (scales), x_i <-> x_j (swaps),
composed in the order given by Gaussian elimination of a 16x16 matrix M
(the substitution computes p(Mx) coefficients; i.e. coefficient map M^T).

The shear is applied in pair blocks: for each total multiplicity s of (i,j)
and each multiset 'rest' of the other 14 types, the coefficients over the
split (multiplicity a of i, s-a of j) form a vector of length s+1, and the
shear maps new_k = sum_{a>=k} C(a,k) c^{a-k} old_a.
"""
import numpy as np
from itertools import combinations_with_replacement

class Subst7:
    def __init__(self, M):
        self.mults=np.array(list(combinations_with_replacement(range(16),7)),dtype=np.int8)
        self.N=len(self.mults)
        self.midx={tuple(m):i for i,m in enumerate(map(tuple,self.mults))}
        self.ops=self._elementary_ops(M)
        self.counts=self.mults.astype(np.int64)  # (N,7) values
        self._pre={}   # shear precomp cache
        self._swapcache={}
    @staticmethod
    def _elementary_ops(W):
        d=W.shape[0]; M=W.copy(); ops=[]
        for col in range(d):
            piv=next(r for r in range(col,d) if abs(M[r,col])>1e-10)
            if piv!=col:
                E=np.eye(d,dtype=complex); E[col,col]=0;E[piv,piv]=0;E[col,piv]=1;E[piv,col]=1
                ops.append(('swap',col,piv)); M=E@M
            dd=M[col,col]
            if abs(dd-1)>1e-12:
                E=np.eye(d,dtype=complex); E[col,col]=1/dd; ops.append(('scale',col,1/dd)); M=E@M
            for r in range(d):
                if r==col: continue
                cc=M[r,col]
                if abs(cc)>1e-12:
                    E=np.eye(d,dtype=complex); E[r,col]=-cc; ops.append(('shear',r,col,-cc)); M=E@M
        return ops
    def _count_type(self,i):
        return (self.mults==i).sum(axis=1).astype(np.int64)
    def _swap_perm(self,i,j):
        key=(i,j)
        if key in self._swapcache: return self._swapcache[key]
        perm=np.zeros(self.N,dtype=np.int64)
        for k,m in enumerate(map(tuple,self.mults)):
            mm=tuple(sorted(i if v==j else (j if v==i else v) for v in m))
            perm[k]=self.midx[mm]
        self._swapcache[key]=perm
        return perm
    def _precomp(self,i,j):
        key=(i,j)
        if key in self._pre: return self._pre[key]
        cnt_i=self._count_type(i); cnt_j=self._count_type(j)
        s=cnt_i+cnt_j
        others=[t for t in range(16) if t not in (i,j)]
        powt=np.zeros(16,dtype=np.int64)
        for rank,t in enumerate(others): powt[t]=14**rank
        code=(powt[self.mults]).sum(axis=1)
        order=np.lexsort((cnt_i,code,s))
        s_sorted=s[order]; code_sorted=code[order]; cnt_sorted=cnt_i[order]
        blocks={}
        for sv in range(8):
            idx=np.nonzero(s_sorted==sv)[0]
            if len(idx)==0: continue
            cs=code_sorted[idx]
            n_groups=len(idx)//(sv+1)
            assert len(idx)%(sv+1)==0
            c2=cs.reshape(n_groups,sv+1)
            assert np.all(c2==c2[:,:1]),(i,j,sv,'code not constant per group')
            a2=cnt_sorted[idx].reshape(n_groups,sv+1)
            assert np.array_equal(a2,np.broadcast_to(np.arange(sv+1),(n_groups,sv+1))),(i,j,sv,'cnt pattern')
            blocks[sv]=idx
        self._pre[key]=(order,blocks)
        return self._pre[key]
    def apply(self,coefs):
        coefs=coefs.astype(complex,copy=True)
        for op in self.ops:
            if op[0]=='scale':
                _,i,val=op; d=1.0/val
                pw=d**self._count_type(i)
                coefs=coefs*pw
            elif op[0]=='swap':
                _,i,j=op; perm=self._swap_perm(i,j)
                new=np.empty_like(coefs); new[perm]=coefs
                coefs=new
            else:
                _,i,j,c_op=op; cc=-c_op
                order,blocks=self._precomp(i,j)
                cs=coefs[order]
                out=np.empty_like(cs)
                for sv,idx in blocks.items():
                    G=len(idx)//(sv+1)
                    blk=cs[idx].reshape(G,sv+1)
                    # T[k,a]=C(a,k) cc^{a-k} for k<=a ; new = old @ T^T
                    T=np.zeros((sv+1,sv+1),dtype=complex)
                    from math import comb
                    for a in range(sv+1):
                        for k in range(a+1):
                            T[k,a]=comb(a,k)*(cc**(a-k))
                    out[idx]=(blk@T.T).reshape(-1)
                new=np.empty_like(coefs); new[order]=out
                coefs=new
        return coefs
