"""Numerically stable substitution Sym^7(M) via SVD + Givens rotations.

M = U_s S Vh.  p(Mx) = p(U_s (S (Vh x))): apply the unitary Vh, then the
diagonal S, then the unitary U_s.

A unitary substitution p(Wx) is applied exactly as a product of Givens
rotations (each a 2x2 unitary on a variable pair).  On the symmetric tensor
a Givens rotation acts on the pair-split blocks by the symmetric power
Sym^s(G), which is unitary, so the unitary steps do not amplify errors.
The diagonal step multiplies each monomial by prod_i S_i^{m_i} (no
cancellation).
"""
import numpy as np
from math import comb
from n7_subst import Subst7

class StableSubst7:
    def __init__(self, M):
        self.base=Subst7(np.eye(16))
        self.M=np.asarray(M,dtype=complex)
        U,S,Vh=np.linalg.svd(self.M)
        self.units=[Vh,U]; self.diag=S
        self._rotcache={}
    # ---- Givens decomposition W = G_1^dag ... G_m^dag D ----
    def _givens(self,W):
        key=id(W)
        if key in self._rotcache: return self._rotcache[key]
        A=np.array(W,dtype=complex,copy=True); d=A.shape[0]; rots=[]
        for j in range(d):
            for i in range(j+1,d):
                a=A[j,j]; b=A[i,j]
                if abs(b)<1e-15: continue
                r=np.hypot(abs(a),abs(b))
                if abs(a)<1e-300:
                    c=0.0; s=np.conj(b)/abs(b)
                else:
                    c=abs(a)/r; s=a*np.conj(b)/(r*abs(a))
                G=np.array([[c,s],[-np.conj(s),c]],dtype=complex)
                rows=[j,i]; A[rows,:]=G@A[rows,:]
                rots.append((j,i,G))
        D=np.diag(A).copy()
        # W = G_1^dag ... G_m^dag D ; application order: D, then G_m^dag,...,G_1^dag
        self._rotcache[key]=(rots,D)
        return rots,D
    # ---- pair-block application of a 2x2 G on (x_i,x_j) ----
    def _apply_pair(self,coefs,i,j,G):
        base=self.base; order,blocks=base._precomp(i,j)
        cs=coefs[order]; out=np.empty_like(cs)
        G=np.asarray(G,dtype=complex)
        for sv,idx in blocks.items():
            Gp=sv+1
            M=np.zeros((Gp,Gp),dtype=complex)
            # monomial x_i^a x_j^(s-a) -> sum_k M[k,a] x_i^k x_j^(s-k)
            # x_i' = G00 x_i + G01 x_j ; x_j' = G10 x_i + G11 x_j
            for a in range(sv+1):
                # (G00 xi + G01 xj)^a
                P1=np.zeros(a+1,dtype=complex)
                for k1 in range(a+1):
                    P1[k1]=comb(a,k1)*(G[0,0]**k1)*(G[0,1]**(a-k1))
                # (G10 xi + G11 xj)^(s-a)
                P2=np.zeros(sv-a+1,dtype=complex)
                for k2 in range(sv-a+1):
                    P2[k2]=comb(sv-a,k2)*(G[1,0]**k2)*(G[1,1]**(sv-a-k2))
                for k1 in range(a+1):
                    for k2 in range(sv-a+1):
                        M[k1+k2,a]+=P1[k1]*P2[k2]
            Gblk=cs[idx].reshape(len(idx)//Gp,Gp)
            out[idx]=(Gblk@M.T).reshape(-1)
        new=np.empty_like(coefs); new[order]=out
        return new
    def _apply_unitary(self,coefs,W):
        rots,D=self._givens(W)
        d=len(D)
        # Sequential substitutions apply each new map on the OUTSIDE:
        # to compute p(Wx) with W=G_1^dag...G_m^dag D, apply the pair maps
        # G_1^dag, G_2^dag, ..., G_m^dag in the recorded order, then D.
        P=np.array([[0,1],[1,0]],dtype=complex)
        for (j,i,G) in rots:
            Gd=G.conj().T
            Gij=P@Gd@P
            coefs=self._apply_pair(coefs,i,j,Gij)
        pw=np.ones(len(coefs),dtype=complex)
        for i2 in range(d):
            if abs(D[i2]-1)>1e-14:
                pw=pw*(D[i2]**self.base._count_type(i2))
        coefs=coefs*pw
        return coefs
    def apply(self,coefs):
        coefs=np.asarray(coefs,dtype=complex)
        # M = U_s S Vh = U_s o S o Vh ; substitutions apply first-leftmost:
        # apply U_s first, then S, then Vh.
        coefs=self._apply_unitary(coefs,self.units[1])
        S=self.diag
        pw=np.ones(len(coefs),dtype=complex)
        for i2 in range(len(S)):
            pw=pw*(S[i2]**self.base._count_type(i2))
        coefs=coefs*pw
        coefs=self._apply_unitary(coefs,self.units[0])
        return coefs
    def _pair_matrix(self,G,sv):
        M=np.zeros((sv+1,sv+1),dtype=complex)
        for a in range(sv+1):
            P1=np.zeros(a+1,dtype=complex)
            for k1 in range(a+1): P1[k1]=comb(a,k1)*(G[0,0]**k1)*(G[0,1]**(a-k1))
            P2=np.zeros(sv-a+1,dtype=complex)
            for k2 in range(sv-a+1): P2[k2]=comb(sv-a,k2)*(G[1,0]**k2)*(G[1,1]**(sv-a-k2))
            for k1 in range(a+1):
                for k2 in range(sv-a+1): M[k1+k2,a]+=P1[k1]*P2[k2]
        return M
    def _apply_pair_adjoint(self,coefs,i,j,G):
        base=self.base; order,blocks=base._precomp(i,j)
        cs=coefs[order]; out=np.empty_like(cs)
        G=np.asarray(G,dtype=complex)
        for sv,idx in blocks.items():
            Gp=sv+1
            M=self._pair_matrix(G,sv)
            blk=cs[idx].reshape(len(idx)//Gp,Gp)
            out[idx]=(blk@np.conj(M)).reshape(-1)
        new=np.empty_like(coefs); new[order]=out
        return new
    def _apply_unitary_adjoint(self,coefs,W):
        rots,D=self._givens(W)
        # adjoint applies D^dag first, then the pair adjoints in reverse order
        pw=np.ones(len(coefs),dtype=complex)
        for i2 in range(len(D)):
            if abs(D[i2]-1)>1e-14:
                pw=pw*(np.conj(D[i2])**self.base._count_type(i2))
        coefs=coefs*pw
        P=np.array([[0,1],[1,0]],dtype=complex)
        for (j,i,G) in reversed(rots):
            Gij=P@G.conj().T@P
            coefs=self._apply_pair_adjoint(coefs,i,j,Gij)
        return coefs
    def apply_adjoint(self,coefs):
        coefs=np.asarray(coefs,dtype=complex)
        # S = S_{U_s} o S_S o S_{Vh};  S^dag = S_{Vh}^dag o S_S o S_{U_s}^dag
        coefs=self._apply_unitary_adjoint(coefs,self.units[0])
        S=self.diag
        pw=np.ones(len(coefs),dtype=complex)
        for i2 in range(len(S)):
            pw=pw*(S[i2]**self.base._count_type(i2))
        coefs=coefs*pw
        coefs=self._apply_unitary_adjoint(coefs,self.units[1])
        return coefs
