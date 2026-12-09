"""Blocks of the intermediate-weight letter projector P_int (wt in {1,2,3}).

P_w = coefficient of x^w in  E(x) = (x)_s A(x),  A(x) = |0><0| + x (I - |0><0|)
is the projection onto weight-w letters (symplectic weight).  Since
A(x) in A_1, the blocks of E(x) are
   (x)_alpha Q_alpha^dag (x)_{s in S_alpha} B_alpha(A(x)) Q_alpha ,
a polynomial in x of degree <= 7, and P_w's blocks are interpolated from the
values at x = 0..7.  P_int = P_1 + P_2 + P_3.
Saves n7_pint.pkl (blocks P_int,rho).
"""
import numpy as np, itertools, time, pickle
t0=time.time()
with open('n7_setup.pkl','rb') as f: S=pickle.load(f)
blocks=S['blocks']; binfo=S['binfo']; Qs=S['Qs']; nn=S['nn']; n_total=S['n_total']
dloc=np.load('n4_local.npz')
L=dloc['L']; B0=dloc['B0']; B1=dloc['B1']; lam=dloc['lam']
n=len(blocks); mvals=[b[2] for b in blocks]
# local pair-type data
def det(A): return (A[0][0]*A[1][1]-A[0][1]*A[1][0])%4
def mm(A,B): return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(2))%4 for j in range(2)) for i in range(2))
J=((0,1),(3,0))
def is_sp(A):
    AT=tuple(zip(*A)); return mm(mm(AT,J),A)==tuple(tuple(x%4 for x in r) for r in J)
labels=[(a,b) for a in range(4) for b in range(4)]
li={l:i for i,l in enumerate(labels)}
Sp=[A for A in [((a,b),(c,d)) for a,b,c,d in itertools.product(range(4),repeat=4)] if det(A)%2==1 and is_sp(A)]
def act(A,v): return ((A[0][0]*v[0]+A[0][1]*v[1])%4,(A[1][0]*v[0]+A[1][1]*v[1])%4)
seen=set(); lorbits=[]
for a in labels:
    for b in labels:
        if (a,b) in seen: continue
        o=set((act(S,a),act(S,b)) for S in Sp); seen|=o; lorbits.append(sorted(o))
ltype={}
for t,o in enumerate(lorbits):
    for p in o: ltype[p]=t
t0_=ltype[((0,0),(0,0))]
# coordinates of I in the L basis
Lmat=np.array([l.ravel() for l in L]).T  # 256 x 16
cI,res,rank,sv=np.linalg.lstsq(Lmat,np.eye(16).ravel(),rcond=None)
print('I coordinates residual %.2e rank %d'%(np.linalg.norm(Lmat@cI-np.eye(16).ravel()),rank),flush=True)
e0=np.zeros(16); e0[t0_]=1.0
cQ=cI-e0   # Q = I - |0><0|
print('cI',np.round(cI,6),flush=True)
print('cQ',np.round(cQ,6),flush=True)
def lblock(alpha,coef):
    if alpha==0: return np.tensordot(coef,B0,axes=(0,0))
    if alpha==1: return np.tensordot(coef,B1,axes=(0,0))
    return np.array([[np.dot(coef,lam[alpha-2])]],dtype=complex)
def compress_same(alpha,part,R):
    # Q_alpha^dag (R (x) ... (x) R) Q_alpha, c = sum(part)
    Q=Qs[(alpha,part)]; c=sum(part); n_=nn[alpha]; m=Q.shape[1]
    if c==0: return np.ones((1,1),dtype=complex)
    T=Q.reshape((n_,)*c+(m,))
    T=np.ascontiguousarray(T)
    for s in range(c):
        T=np.tensordot(R,T,axes=([1],[s]))
        T=np.moveaxis(T,0,s)
    T=np.ascontiguousarray(T).reshape((n_**c,m))
    return Q.conj().T@T
# evaluate E(x) blocks at x=0..7
X=np.arange(8,dtype=float)
Pw=[[np.zeros((mvals[i],mvals[i]),dtype=complex) for _ in range(8)] for i in range(n)]
for bi in range(n):
    sites_by_class,parts,mval,dval=binfo[bi]
    for xi,xv in enumerate(X):
        coef=e0+xv*cQ
        Y=None
        for a in range(5):
            sites=sites_by_class[a]
            if not sites: continue
            R=lblock(a,coef)
            Xa=compress_same(a,parts[a],R)
            Y=Xa if Y is None else np.kron(Y,Xa)
        Pw[bi][xi]=Y
# interpolate: coefficient of x^w, w=0..7 (Vandermonde)
V=np.vander(X,8,increasing=True)  # rows: x values, cols: powers
Pint=[]
for bi in range(n):
    vals=np.array(Pw[bi])  # (8, m, m)
    # solve V c = vals  -> c (8,m,m) coefficient of x^w
    coeff=np.linalg.solve(V,vals.reshape(8,-1)).reshape(8,mvals[bi],mvals[bi])
    Pint.append(coeff[1]+coeff[2]+coeff[3])
    if bi%100==0: print('block',bi,'t=%.1f'%(time.time()-t0),flush=True)
dvals=np.array([b[3] for b in blocks])
with open('n7_pint.pkl','wb') as f: pickle.dump({'Pint':Pint,'t0':t0_,'cI':cI},f,protocol=4)
tr=sum(dvals[i]*np.trace(Pint[i]).real for i in range(n))
print('rank check: sum d_rho Tr(Pint_rho) = %.3f (expect 122955)'%tr,flush=True)
with open('n7_pint.pkl','rb') as f: print('saved n7_pint.pkl; t=%.0f'%(time.time()-t0))
