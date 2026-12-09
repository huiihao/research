"""Invert the n=7 local Schur-Weyl transforms R_alpha(c), alpha=0,1, c=0..7.

Saves n7_local_R{alpha}_c{c}_inv.npy and prints a condition estimate
||R||*||R^-1|| (Frobenius norms).
"""
import numpy as np, time
for alpha in (0,1):
    for c in range(8):
        t0=time.time()
        z=np.load('n7_local_R%d_c%d.npz'%(alpha,c),allow_pickle=True)
        R=z['R']
        if R.shape[0]<=1:
            Rinv=np.ones_like(R)
        else:
            Rinv=np.linalg.inv(R)
        np.save('n7_local_R%d_c%d_inv.npy'%(alpha,c),Rinv)
        cond=np.linalg.norm(R)*np.linalg.norm(Rinv)
        print('R%d_c%d shape %s cond_est %.2e t=%.0f s'%(alpha,c,R.shape,cond,time.time()-t0),flush=True)
print('done')
