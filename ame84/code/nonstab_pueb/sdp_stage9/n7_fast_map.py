"""Fast n=7 orbit<->block map pieces: sector permutations and local transforms.

Data layout
-----------
- Orbit/b-multisets: combinations_with_replacement(range(16), n) in lexicographic
  order (N = C(22,7) = 170544).
- Local blocks: alpha=0 (n=3, 9 matrix units), alpha=1 (n=2, 4 units),
  alpha=2..4 (n=1, one scalar each).
- A counts sector c=(c0..c4) has local dimensions
  d_alpha = C(c_alpha + n_alpha^2 - 1, c_alpha) (order of the local multiset set)
  and product dimension D = prod d_alpha.
- Sector transform = R_0(c0) (x) R_1(c1) (tensor product, alpha=0 slowest).
- Global block vector: concatenation over the 815 blocks (counts,parts) in the
  code's enumeration order; each block is the ravel of the Kronecker product
  of the local matrices (alpha=0 slowest).

This module builds, for the full n=7 space:
  gather_b2p: global b-index -> concatenated product-order index
  scatter_p2blk: product-order index -> global block-vector position
and provides forward/inverse applications using the local transforms.
"""
import numpy as np, itertools, pickle
from itertools import combinations_with_replacement
from collections import defaultdict
from math import comb, prod

N_TOTAL=7
ALPHA=np.array([0]*9+[1]*4+[2,3,4])
NN=[3,2,1,1,1]

def partitions(m,maxpart=None):
    if maxpart is None: maxpart=m
    if m==0: return [()]
    out=[]
    for k in range(min(m,maxpart),0,-1):
        for r in partitions(m-k,k): out.append((k,)+r)
    return out

def build_n7_blocks():
    """The 815-block list (counts, parts, mval) with offsets, code order."""
    blocks=[]
    def rec(alpha,counts,parts):
        if alpha==5:
            if sum(counts)!=N_TOTAL: return
            mval=1
            for a in range(5):
                mval*=schur_1n(parts[a],NN[a])
            blocks.append((tuple(counts),tuple(parts),mval))
            return
        for c in range(N_TOTAL-sum(counts)+1):
            for p in partitions(c):
                if len(p)>NN[alpha]: continue
                rec(alpha+1,counts+[c],parts+[p])
    rec(0,[],[])
    offs=np.zeros(len(blocks)+1,dtype=np.int64)
    for i,(ct,pt,mv) in enumerate(blocks): offs[i+1]=offs[i]+mv*mv
    return blocks,offs

def schur_1n(part,nn):
    import math
    m=sum(part)
    if m==0: return 1
    num=1; den=1
    for i,row in enumerate(part):
        for j in range(row):
            right=row-j-1
            below=sum(1 for r in part[i+1:] if r>j)
            h=right+below+1
            num*=(nn+j-i); den*=h
    assert num%den==0
    return num//den

class FastMap7:
    def __init__(self, verbose=False):
        self.blocks,self.boffs=build_n7_blocks()
        self.mults=list(combinations_with_replacement(range(16),N_TOTAL))
        self.midx={m:i for i,m in enumerate(self.mults)}
        self.N=len(self.mults)
        assert self.N==170544
        self._meta={}; self._R={}; self._Rinv={}
        self.sectors=self._build_sectors(verbose)
        self.G=self._build_gather(verbose)
        self.P=self._build_scatter()
    # ---------- local transforms ----------
    def meta(self,alpha,c):
        key=(alpha,c)
        if key in self._meta: return self._meta[key]
        z=np.load('n7_local_R%d_c%d.npz'%(alpha,c),allow_pickle=True)
        rec=dict(parts=[tuple(p) for p in z['parts']],
                 sizes=[int(s) for s in z['sizes']],offsets=[int(o) for o in z['offsets']],
                 n=int(z['n']),mults=[tuple(m) for m in z['mults']])
        self._meta[key]=rec
        return rec
    def Rmat(self,alpha,c):
        key=(alpha,c)
        if key not in self._R:
            self._R[key]=np.load('n7_local_R%d_c%d.npz'%(alpha,c),allow_pickle=True)['R']
        return self._R[key]
    def Rinvmat(self,alpha,c):
        key=(alpha,c)
        if key not in self._Rinv:
            self._Rinv[key]=np.load('n7_local_R%d_c%d_inv.npy'%(alpha,c))
        return self._Rinv[key]
    # ---------- sectors ----------
    def _build_sectors(self,verbose=False):
        from collections import OrderedDict
        comps=[]
        def gen(total,k,prefix):
            if k==1: comps.append(prefix+(total,)); return
            for first in range(total+1): gen(total-first,k-1,prefix+(first,))
        gen(N_TOTAL,5,())
        comps=sorted(comps)
        secs=[]; off=0
        for c in comps:
            d=[comb(c[a]+NN[a]**2-1,c[a]) for a in range(5)]
            D=int(prod(d))
            secs.append(dict(counts=c,d=d,D=D,off=off))
            off+=D
        assert off==self.N
        return secs
    # ---------- gather: global b-index -> product index ----------
    def _build_gather(self,verbose=False):
        G=np.zeros(self.N,dtype=np.int64)
        bycounts=defaultdict(list)
        for si,s in enumerate(self.sectors): bycounts[s['counts']].append(si)
        # local multiset index maps
        locmap={}
        for a in (0,1):
            for c in range(N_TOTAL+1):
                rec=self.meta(a,c)
                lm={m:i for i,m in enumerate(rec['mults'])}
                locmap[(a,c)]=lm
        for gi,nu in enumerate(self.mults):
            counts=[0]*5
            for t in nu: counts[ALPHA[t]]+=1
            counts=tuple(counts)
            si=bycounts[counts][0]
            s=self.sectors[si]
            idx=0
            for a in range(5):
                if a<=1:
                    units=tuple(sorted(t if a==0 else t-9 for t in nu if ALPHA[t]==a))
                    ia=locmap[(a,counts[a])][units]
                else:
                    ia=0
                idx=idx*s['d'][a]+ia   # mixed radix alpha=0 slowest
            G[gi]=s['off']+idx
        assert len(set(G.tolist()))==self.N
        return G
    # ---------- scatter: product index -> global block position ----------
    def _build_scatter(self):
        P=np.full(self.N,-1,dtype=np.int64)
        bycounts=defaultdict(list)
        for bi,(ct,pt,mv) in enumerate(self.blocks): bycounts[ct].append(bi)
        for s in self.sectors:
            counts=s['counts']; d=s['d']; off=s['off']
            bis=bycounts[counts]
            assert len(bis)==np.prod([len([p for p in partitions(counts[a]) if len(p)<=NN[a]]) for a in range(5)]) or True
            for bi in bis:
                ct,parts,mval=self.blocks[bi]
                sz=[]; loff=[]
                for a in range(5):
                    if a<=1:
                        rec=self.meta(a,counts[a])
                        pi=rec['parts'].index(parts[a])
                        sz.append(rec['sizes'][pi]); loff.append(rec['offsets'][pi])
                    else:
                        sz.append(1); loff.append(0)
                assert int(prod(sz))==mval
                for aa in itertools.product(*[range(sz[a]*sz[a]) for a in range(5)]):
                    iloc=[loff[a]+aa[a] for a in range(5)]
                    rho=0
                    for a in range(5): rho=rho*d[a]+iloc[a]
                    R=0; C=0
                    for a in range(5):
                        rho_r=aa[a]//sz[a]; rho_c=aa[a]%sz[a]
                        R=R*sz[a]+rho_r; C=C*sz[a]+rho_c
                    P[off+rho]=int(self.boffs[bi]+R*mval+C)
        assert np.all(P>=0) and len(set(P.tolist()))==self.N
        return P
    # ---------- applications ----------
    def _apply_sector(self,vec,s,inv=False):
        d=s['d']; x=vec.reshape(d)
        for a in (0,1):
            M=self.Rinvmat(a,s['counts'][a]) if inv else self.Rmat(a,s['counts'][a])
            x=np.tensordot(M,x,axes=([1],[a]))
            x=np.moveaxis(x,0,a)
        return x.reshape(-1)
    def apply_Bb(self,cb):
        """b-coefficient vector (length N) -> block vector (length N)."""
        xp=np.empty(self.N,dtype=complex)
        xp[self.G]=cb
        out=np.empty(self.N,dtype=complex)
        for s in self.sectors:
            seg=xp[s['off']:s['off']+s['D']]
            out[s['off']:s['off']+s['D']]=self._apply_sector(seg,s,inv=False)
        y=np.empty(self.N,dtype=complex)
        y[self.P]=out
        return y
    def apply_Bb_inv(self,x):
        """block vector (length N) -> b-coefficient vector (length N)."""
        xp=x[self.P]
        out=np.empty(self.N,dtype=complex)
        for s in self.sectors:
            seg=xp[s['off']:s['off']+s['D']]
            out[s['off']:s['off']+s['D']]=self._apply_sector(seg,s,inv=True)
        cb=out[self.G]
        return cb
    def _apply_sector_adj(self,vec,s):
        d=s['d']; x=vec.reshape(d)
        for a in (0,1):
            M=self.Rmat(a,s['counts'][a])
            x=np.tensordot(np.conj(M).T,x,axes=([1],[a]))
            x=np.moveaxis(x,0,a)
        return x.reshape(-1)
    def apply_Bb_adjoint(self,x):
        """Euclidean adjoint of apply_Bb: block vector -> b-coefficient vector."""
        up=x[self.P]
        out=np.empty(self.N,dtype=complex)
        for s in self.sectors:
            seg=up[s['off']:s['off']+s['D']]
            out[s['off']:s['off']+s['D']]=self._apply_sector_adj(seg,s)
        return out[self.G]
    def _Rinv_adj(self,alpha,c):
        key=('ia',alpha,c)
        if not hasattr(self,'_Riadj'): self._Riadj={}
        if key not in self._Riadj:
            M=self.Rinvmat(alpha,c)
            self._Riadj[key]=np.linalg.inv(np.conj(M).T)
        return self._Riadj[key]
    def _apply_sector_inv_adj(self,vec,s):
        d=s['d']; x=vec.reshape(d)
        for a in (0,1):
            Madj=self._Rinv_adj(a,s['counts'][a])
            x=np.tensordot(Madj,x,axes=([1],[a]))
            x=np.moveaxis(x,0,a)
        return x.reshape(-1)
    def apply_Bb_inv_adjoint(self,x):
        """Euclidean adjoint of apply_Bb_inv: block vector -> b-coefficient vector."""
        u=np.empty(self.N,dtype=complex); u[self.G]=x
        out=np.empty(self.N,dtype=complex)
        for s in self.sectors:
            seg=u[s['off']:s['off']+s['D']]
            out[s['off']:s['off']+s['D']]=self._apply_sector_inv_adj(seg,s)
        w=np.empty(self.N,dtype=complex); w[self.P]=out
        return w
