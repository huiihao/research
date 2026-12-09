import numpy as np, torch
import ame_fullopt as A
import ame_4branch as M
B=A.build_near().reshape((4,)*8).astype(np.complex128)
rng=np.random.default_rng(11)
P1=tuple(rng.permutation(8)); P2=tuple(rng.permutation(8))
states=[B,B.transpose(P1),B.transpose(P2)]
for nm,s in zip(['B','B1','B2'],states):
    ds=sorted(((float(np.linalg.norm((M.flat(s,SS)@M.flat(s,SS).conj().T)-np.eye(256)/256)**2),SS)) for SS in A.subs)[-1]
    print(nm,'worst',ds,flush=True)
X=M.prep(states)
print('X MB',X.numel()*X.element_size()/1e6,flush=True)
M.optimize(X,3,starts=24,steps=400)
