"""n=4 DUAL (Farkas) SDP for the Gamma relaxation: feasibility test.

Primal R0 (full Hermitian block space, all 3876 orbitals):
  find Hermitian blocks X_rho >> 0 with
    C1_o : gamma_{a0} = gamma_{aa}          (15 complex eq)
    C2_o : sum_b gamma_{ab} = 256 gamma_{aa} (15 complex eq)
    C3   : sum_a gamma_{aa} = 256
    C4   : sum_ab gamma_{ab} = 65536
    KL_j : (1/256) sum_i K_j(i) A_i - A_j  = 0 (j=2), >= 0 (j=0,1,3,4)
The AME(4,4) averaged Gamma is a feasible point (Gate 1 witness), so the dual
    max b.y  s.t.  sum_i y_i d_rho H_{i,rho} <= 0 for every block rho, y_ineq>=0
must be bounded with optimum 0.  H = Hermitian parts of the constraint elements.
This script builds the constraint elements via the validated product formula and
solves the dual with SCS.
"""
import numpy as np, itertools, time
from math import factorial
from functools import lru_cache
import cvxpy as cp
t0=time.time()
src=open('n4_blocks_test.py').read()
cut=src.index('tests=[(0,0,0,0)')
exec(src[:cut])
n_total=4
vrep={'z':(0,0),'h':(2,0),'p':(1,0)}
vsize={'z':1,'h':3,'p':12}
letter_orbits=[]
for combo in itertools.combinations_with_replacement('zhp',4):
    cnt={c:combo.count(c) for c in 'zhp'}
    size=factorial(4)
    for c in 'zhp': size//=factorial(cnt[c])
    for c in 'zhp': size*=vsize[c]**(cnt[c])
    labs=[vrep[c] for c in combo]
    letter_orbits.append((combo,size,tuple(labs)))
osz=np.array([len(o) for o in lorbits])
li={l:i for i,l in enumerate(labels)}
tp_loc=np.zeros((16,16),dtype=int)
for ia,la in enumerate(labels):
    for ib,lb in enumerate(labels): tp_loc[ia,ib]=ltype[(la,lb)]
Mcoef={}; Dcoef={}
for c,v in vrep.items():
    cnt=np.zeros(16)
    for ib in range(16): cnt[tp_loc[li[v],ib]]+=1.0
    Mcoef[c]=cnt/osz
    dv=tp_loc[li[v],li[v]]
    Dcoef[c]=np.eye(16)[dv]/osz[dv]
binfo=[]
for counts,parts,mval,dval in blocks:
    cls=site_class(counts)
    sites_by_class=[[s for s in range(n_total) if cls[s]==a] for a in range(5)]
    binfo.append((sites_by_class,parts,mval,dval))
dvals=np.array([dval for counts,parts,mval,dval in blocks])
from youngq import young_Q as _yq
@lru_cache(None)
def Qcache(alpha,part):
    return _yq(tuple(part),nn[alpha])
def local_block(alpha,coef):
    if alpha==0: return np.tensordot(coef,B0,axes=(0,0))
    if alpha==1: return np.tensordot(coef,B1,axes=(0,0))
    return np.array([[np.dot(coef,lam[alpha-2])]],dtype=complex)
def compress(alpha,part,coefs):
    Q=Qcache(alpha,part)
    M=np.ones((1,1),dtype=complex)
    for cf in coefs: M=np.kron(M,local_block(alpha,cf))
    return Q.conj().T@M@Q
def element_blocks(coefs_per_site,denom=1,perms=None):
    n=len(coefs_per_site)
    if perms is None: perms=list(itertools.permutations(range(n)))
    acc=[None]*len(blocks)
    for perm in perms:
        for bi,(sites_by_class,parts,mval,dval) in enumerate(binfo):
            Y=None
            for a in range(5):
                sites=sites_by_class[a]
                if not sites: continue
                Xa=compress(a,parts[a],[coefs_per_site[perm[s]] for s in sites])
                Y=Xa if Y is None else np.kron(Y,Xa)
            acc[bi]=Y if acc[bi] is None else acc[bi]+Y
    return [A/denom for A in acc]
def const_blocks(vec,cval):
    # blocks of sum_t cval*L_t = cval * all-ones local matrix
    coef=np.full(16,cval)
    return element_blocks([coef]*n_total,1,perms=[tuple(range(n_total))])
ALLPERMS=list(itertools.permutations(range(n_total)))
# ---- per-letter-orbit elements ----
A1={}; A2={}; D={}
for combo,size,labs in letter_orbits:
    types=list(combo)
    coefA0=[np.eye(16)[tp_loc[li[vrep[c]],0]]/osz[tp_loc[li[vrep[c]],0]] for c in types]
    A1[combo]=element_blocks(coefA0,factorial(n_total),ALLPERMS)
    A2[combo]=element_blocks([Mcoef[c] for c in types],factorial(n_total),ALLPERMS)
    D[combo]=element_blocks([Dcoef[c] for c in types],factorial(n_total),ALLPERMS)
    print('orbit',combo,'done t=%.1f'%(time.time()-t0),flush=True)
def kraw(j,i,n,q):
    from math import comb
    return sum(((-1)**al)*(q-1)**(j-al)*comb(i,al)*comb(n-i,j-al) for al in range(j+1))
def wt(combo): return 4-combo.count('z')
Aforms=[None]*5
for j in range(5):
    acc=[np.zeros((mval,mval),dtype=complex) for counts,parts,mval,dval in blocks]
    for combo,size,labs in letter_orbits:
        if wt(combo)==j:
            for bi in range(len(blocks)): acc[bi]+=size*A1[combo][bi]
    Aforms[j]=acc
# ---- constraint elements: list of (blocks, rhs, kind) kind 'eq_re','eq_im','ineq' ----
rows=[]  # (blocks, rhs, kind)
rows.append((D[('z','z','z','z')],1.0,'eqpair','C0'))   # Gamma_{00}=1
for combo,size,labs in letter_orbits:
    M=[A1[combo][bi]-D[combo][bi] for bi in range(len(blocks))]
    rows.append((M,0.0,'eqpair','C1 '+''.join(combo)))
for combo,size,labs in letter_orbits:
    M=[A2[combo][bi]-256.0*D[combo][bi] for bi in range(len(blocks))]
    rows.append((M,0.0,'eqpair','C2 '+''.join(combo)))
Iblocks=[np.eye(mval,dtype=complex) for counts,parts,mval,dval in blocks]
rows.append((Iblocks,256.0,'eqpair','C3'))
C4=const_blocks(np.ones(16),1.0)
rows.append((C4,65536.0,'eqpair','C4'))
for j in range(5):
    M=[sum(kraw(j,i,4,16)*Aforms[i][bi] for i in range(5))/256.0 - Aforms[j][bi] for bi in range(len(blocks))]
    if j==2: rows.append((M,0.0,'eqpair','KL j=2'))
    else: rows.append((M,0.0,'ineq','KL j=%d'%j))
# expand to real rows with Hermitian parts and real embeddings
eqR=[]; eqb=[]; ineqR=[]; ineqb=[]; tags=[]
def real_embed(H):
    m=H.shape[0]
    R=np.zeros((2*m,2*m))
    R[:m,:m]=H.real; R[:m,m:]=-H.imag; R[m:,:m]=H.imag; R[m:,m:]=H.real
    return R
for blocksM,rhs,kind,tag in rows:
    m=len(blocksM)
    if kind=='eqpair':
        Hre=[(blocksM[bi]+blocksM[bi].conj().T)/2 for bi in range(m)]
        Him=[(blocksM[bi]-blocksM[bi].conj().T)/(2j) for bi in range(m)]
        eqR.append([real_embed(H) for H in Hre]); eqb.append(rhs); tags.append(tag+' re')
        if any(np.linalg.norm(H)>1e-12 for H in Him):
            eqR.append([real_embed(H) for H in Him]); eqb.append(0.0); tags.append(tag+' im')
    else:
        Hre=[(blocksM[bi]+blocksM[bi].conj().T)/2 for bi in range(m)]
        ineqR.append([real_embed(H) for H in Hre]); ineqb.append(rhs); tags.append(tag+' re')
neq=len(eqR); nineq=len(ineqR); nrows=neq+nineq
print('dual rows: %d eq + %d ineq'%(neq,nineq),flush=True)
# ---- dual SDP: max b.y s.t. sum_i y_i d_rho R_{i,rho} <= 0 ----
y=cp.Variable(nrows)
cons=[]
bvec=np.concatenate([np.array(eqb),np.array(ineqb)])
for bi in range(len(blocks)):
    mval=blocks[bi][2]
    # unweighted dual (d_rho>0 absorbed into the primal variable scaling)
    Rb=np.array([R[bi].ravel() for R in eqR]+[R[bi].ravel() for R in ineqR]).T  # (4m^2, nrows)
    expr=cp.reshape(cp.Constant(Rb)@y,(2*mval,2*mval),order='C')
    cons.append(expr << 0)
if nineq>0: cons.append(y[neq:] >= 0)
prob=cp.Problem(cp.Maximize(bvec@y),cons)
print('solving dual with SCS...',flush=True)
prob.solve(solver=cp.SCS,eps=1e-9,max_iters=200000,verbose=True)
print('status',prob.status,'dual value %.6e'%prob.value)
ys=np.array(y.value).ravel()
print('ineq y min %.3e'%np.min(ys[neq:]) if nineq>0 else 'no ineq')
np.savez('n4_dual_sdp_test.npz',ys=ys,neq=neq,nineq=nineq,bvec=bvec)
print('saved n4_dual_sdp_test.npz; total t=%.1f s'%(time.time()-t0))
