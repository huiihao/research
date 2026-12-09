"""n=7 dual (Farkas) SDP for the Gamma relaxation R0 (C1,C2,C3,C4,KL).

Primal R0 over the full Hermitian block space of A = Sym^7(A_1):
  C1_o: gamma_{a0}=gamma_{aa}              (36 complex eq)
  C2_o: sum_b gamma_{ab} = 4096 gamma_{aa} (36 complex eq)
  C3  : sum_a gamma_{aa} = 4096
  C4  : sum_ab gamma_{ab} = 2^24
  KL_j: (4/4^7) sum_i K_j(i;7,16) A_i - A_j = 0 (j=2,3), >=0 (j=0,1,4,5,6,7)
Infeasibility certificate: y with b.y>0 and sum_i y_i d_rho H_{i,rho} <= 0
for every Wedge block rho (H = Hermitian part of the constraint element).
If the dual optimum is 0, R0 is feasible (inconclusive for AME(8,4)).
If the dual is unbounded, R0 (hence the full Gamma relaxation) is infeasible.
"""
import numpy as np, itertools, time, pickle, sys
from math import factorial
from collections import Counter
import cvxpy as cp
t0=time.time()
with open('n7_setup.pkl','rb') as f: S=pickle.load(f)
blocks=S['blocks']; binfo=S['binfo']; nn=S['nn']; n_total=S['n_total']
dvals=np.array([b[3] for b in blocks])
with open('n7_elements.pkl','rb') as f: E=pickle.load(f)
letter_orbits=E['letter_orbits']; M0=E['M0']; M2=E['M2']; D=E['D']; C4=E['C4']
print('loaded elements; %d orbits; t=%.0f'%(len(letter_orbits),time.time()-t0),flush=True)
vsize=[1,3,12]
n=len(blocks)
def blk_sum(aa,bb):
    return [aa[i]-bb[i] for i in range(n)]
def blk_scale(aa,c):
    return [c*aa[i] for i in range(n)]
def blk_add(aa,bb):
    return [aa[i]+bb[i] for i in range(n)]
# trace checks (exact letter-space traces)
def trb(el): return sum(dvals[i]*np.trace(el[i]).real for i in range(n))
exp_M0=[(1.0 if set(combo)=={0} else 0.0) for combo,size in letter_orbits]
for oi,(combo,size) in enumerate(letter_orbits):
    tM0=trb(M0[oi]); tM2=trb(M2[oi]); tD=trb(D[oi])
    if abs(tM0-exp_M0[oi])>1e-8 or abs(tM2-1)>1e-8 or abs(tD-1)>1e-8:
        print('TRACE FAIL orbit',combo,tM0,tM2,tD,flush=True)
print('trace checks done; C4 trace %.3f (expect %.0f); t=%.0f'%(trb(C4),float(16**n_total),time.time()-t0),flush=True)
# constraint rows: list of (element blocks, rhs, kind)
rows=[]
def wt(combo): return n_total-sum(1 for c in combo if c==0)
rows.append((D[0],1.0,'eqpair','C0'))   # Gamma_{00}=1 (all-zero letter orbit)
for oi,(combo,size) in enumerate(letter_orbits):
    rows.append((blk_sum(M0[oi],D[oi]),0.0,'eqpair','C1 '+str(combo)))
for oi,(combo,size) in enumerate(letter_orbits):
    rows.append((blk_sum(M2[oi],blk_scale(D[oi],4096.0)),0.0,'eqpair','C2 '+str(combo)))
# Aforms[j] = sum over letter orbits of weight j of size * M0_o
Aforms=[]
for j in range(n_total+1):
    acc=[np.zeros((blocks[i][2],blocks[i][2]),dtype=complex) for i in range(n)]
    for oi,(combo,size) in enumerate(letter_orbits):
        if wt(combo)==j:
            for i in range(n): acc[i]+=size*M0[oi][i]
    Aforms.append(acc)
def kraw(j,i,nt,q):
    from math import comb
    return sum(((-1)**al)*(q-1)**(j-al)*comb(i,al)*comb(nt-i,j-al) for al in range(j+1))
for j in range(n_total+1):
    M=[sum(kraw(j,i,n_total,16)*Aforms[i][bi] for i in range(n_total+1))/4096.0 - Aforms[j][bi] for bi in range(n)]
    if 1<j<4: rows.append((M,0.0,'eqpair','KL j=%d'%j))
    else: rows.append((M,0.0,'ineq','KL j=%d'%j))
Iblocks=[np.eye(blocks[bi][2],dtype=complex) for bi in range(n)]
rows.append((Iblocks,4096.0,'eqpair','C3'))
rows.append((C4,float(4**14//16),'eqpair','C4'))
print('constraint rows: %d; t=%.0f'%(len(rows),time.time()-t0),flush=True)
# expand to real rows
eqE=[]; eqb=[]; ineqE=[]; ineqb=[]
def herm(M,imag):
    if imag: return [(M[i]-M[i].conj().T)/(2j) for i in range(n)]
    return [(M[i]+M[i].conj().T)/2 for i in range(n)]
def real_embed(H):
    m=H.shape[0]; R=np.zeros((2*m,2*m))
    R[:m,:m]=H.real; R[:m,m:]=-H.imag; R[m:,:m]=H.imag; R[m:,m:]=H.real
    return R
for M,rhs,kind,tag in rows:
    Hre=herm(M,False); Him=herm(M,True)
    ne=sum(np.linalg.norm(H) for H in Him)
    if kind=='eqpair':
        eqE.append([real_embed(H) for H in Hre]); eqb.append(rhs)
        if ne>1e-12:
            eqE.append([real_embed(H) for H in Him]); eqb.append(0.0)
    else:
        ineqE.append([real_embed(H) for H in Hre]); ineqb.append(rhs)
neq=len(eqE); nineq=len(ineqE); nrows=neq+nineq
print('dual rows: %d eq + %d ineq; t=%.0f'%(neq,nineq,time.time()-t0),flush=True)
np.save('n7_dual_eqb.npy',np.array(eqb)); np.save('n7_dual_ineqb.npy',np.array(ineqb))
# dual SDP
y=cp.Variable(nrows)
cons=[]
bvec=np.concatenate([np.array(eqb),np.array(ineqb)])
for bi in range(n):
    mval=blocks[bi][2]
    # unweighted dual: sum y_i H_{i,rho} <= 0 (the d_rho>0 factors are absorbed)
    Rb=np.empty((4*mval*mval,nrows))
    for i in range(neq):
        Rb[:,i]=eqE[i][bi].ravel()
    for i in range(nineq):
        Rb[:,neq+i]=ineqE[i][bi].ravel()
    expr=cp.reshape(cp.Constant(Rb)@y,(2*mval,2*mval),order='C')
    cons.append(expr << 0)
if nineq>0: cons.append(y[neq:] >= 0)
prob=cp.Problem(cp.Maximize(bvec@y),cons)
print('solving n=7 dual SDP with SCS (vars %d, blocks %d)...'%(nrows,n),flush=True)
prob.solve(solver=cp.SCS,eps=1e-8,max_iters=100000,verbose=True)
print('status',prob.status,'dual value %.6e'%prob.value)
ys=np.array(y.value).ravel()
np.save('n7_dual_solution.npy',ys)
print('ineq y min %.3e'%np.min(ys[neq:]))
print('total t=%.0f s'%(time.time()-t0))
