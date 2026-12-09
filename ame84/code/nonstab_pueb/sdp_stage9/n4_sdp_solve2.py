"""Gate 1 solve: build the 108 Hermitian affine blocks and run CVXPY/SCS."""
import numpy as np, itertools, pickle, time
import cvxpy as cp
src=open('n4_blocks_test.py').read()
cut=src.index('tests=[(0,0,0,0)')
exec(src[:cut])
with open('n4_components.pkl','rb') as f: C=pickle.load(f)
free_roots=C['free_roots']; fixed=C['fixed']; pairs=C['pairs']; c0=C['c0']; members=C['members']; mults=C['mults']
with open('n4_vars.pkl','rb') as f: V=pickle.load(f)
fixed_vars=V['fixed_vars']; pairs=V['pairs']; xw=V['xw']; root_index=V['root_index']
comp=np.load('n4_component_sums.npz',allow_pickle=True)
roots=list(comp['roots']); sums=comp['sums']
D=np.load('n4_sdp_constraints.npz')
Aeq=D['Aeq']; beq=D['beq']; Aineq=D['Aineq']; bineq=D['bineq']
nvar=len(xw)
print('nvar',nvar,'Aeq',Aeq.shape)
dims=[(mval,) for counts,parts,mval,dval in blocks]
# precompute derivative component ids per variable
var_desc=[]
for r in fixed_vars: var_desc.append(('F',root_index[r]))
base=len(fixed_vars)
for pi,(r,tr) in enumerate(pairs):
    var_desc.append(('P',root_index[r],root_index[tr],0))
    var_desc.append(('P',root_index[r],root_index[tr],1))
def block_coeffs(bi,mval):
    # Dflat (m^2, nvar) column-major, bflat (m^2,)
    Df=np.zeros((mval*mval,nvar),dtype=complex)
    for k,d in enumerate(var_desc):
        if d[0]=='F':
            M=sums[d[1]][bi]
        else:
            S1=sums[d[1]][bi]; S2=sums[d[2]][bi]
            M=(S1+S2) if d[3]==0 else 1j*(S1-S2)
        Df[:,k]=M.reshape(-1,order='F')
    bf=sums[root_index[c0]][bi].reshape(-1,order='F')
    return Df,bf
t0=time.time()
x=cp.Variable(nvar)
cons=[Aeq@x==beq, Aineq@x>=bineq]
for bi,(counts,parts,mval,dval) in enumerate(blocks):
    Df,bf=block_coeffs(bi,mval)
    X=cp.reshape(Df@x+bf,(mval,mval),order='F')
    cons.append((X+X.H)/2 >> 0)
    if bi%20==0: print('  block %d/%d t=%.0fs'%(bi,len(blocks),time.time()-t0),flush=True)
print('model built t=%.0f s'%(time.time()-t0))
prob=cp.Problem(cp.Minimize(0),cons)
t0=time.time()
prob.solve(solver=cp.SCS,eps=1e-10,max_iters=200000,verbose=False)
print('solver status:',prob.status,' solve time %.1f s'%(time.time()-t0))
print('optimal value',prob.value)
if x.value is not None:
    xv=np.array(x.value).ravel()
    print('eq residual max %.2e'%np.max(np.abs(Aeq@xv-beq)))
    print('ineq min %.2e'%np.min(Aineq@xv-bineq))
    # block PSD check
    mineig=1e9; bad=0
    for bi,(counts,parts,mval,dval) in enumerate(blocks):
        Df,bf=block_coeffs(bi,mval)
        Xv=(Df@xv+bf).reshape((mval,mval),order='F')
        Xh=(Xv+Xv.conj().T)/2
        w=np.linalg.eigvalsh(Xh)
        if w[0]<mineig: mineig=w[0]
        if w[0]<-1e-7: bad+=1
    print('block min eigenvalue %.3e ; blocks with min eig < -1e-7: %d'%(mineig,bad))
    np.save('n4_sdp_solution.npy',xv)
    print('saved n4_sdp_solution.npy')
if x.value is not None: print('distance to witness ||x-xw||=%.3e'%np.linalg.norm(xv-xw))
