"""Reconstruct the exact sparse1024 seed from jiyongparkphysics' note and compare.

Definition (note 2026-11-28T15:01):
  m in F2^10, w(m) = XOR of b_i over set bits i, b=(85,170,286,551,1051,2093,4136,8252,16439,32793)
  amplitude on w(m) = (-1)^{Q(m)}/32, where Q(m) = XOR of m_i m_j over the pairs
  (0,2),(0,5),(0,6),(0,8),(0,9),(1,3),(1,5),(1,8),(2,5),(2,7),(3,5),(4,7),(5,6)
  zero off the support.  Two bits per ququart, party 1 least significant.
"""
import numpy as np
from itertools import combinations

b=[85,170,286,551,1051,2093,4136,8252,16439,32793]
pairs=[(0,2),(0,5),(0,6),(0,8),(0,9),(1,3),(1,5),(1,8),(2,5),(2,7),(3,5),(4,7),(5,6)]
psi=np.zeros(4**8,dtype=complex)
for m in range(1024):
    w=0
    for i in range(10):
        if (m>>i)&1: w^=b[i]
    q=0
    for i,j in pairs:
        q^=((m>>i)&1)&((m>>j)&1)
    psi[w]=(-1.0)**q/32.0
psi=psi.reshape((4,)*8)

ref=np.load(r'D:/lefttosolve/oma-research/sparse1024.npy').reshape((4,)*8)
print('reconstruction norm',np.linalg.norm(psi),'nonzeros',int((np.abs(psi)>1e-12).sum()))
print('ref norm',np.linalg.norm(ref),'nonzeros',int((np.abs(ref)>1e-12).sum()))
print('||recon-ref|| =',np.linalg.norm(psi-ref))
# try reversed party-axis convention too
print('||recon-ref^T|| =',np.linalg.norm(psi-ref.transpose(tuple(range(7,-1,-1)))))
# amplitude values
vals=np.unique(np.round(psi[np.abs(psi)>1e-12].real,10))
print('amplitude values',vals[:6], '...' if len(vals)>6 else '')
