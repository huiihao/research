"""Test the exact affine projection and the manifold projections on the seed."""
import numpy as np, time
import proj

A=np.load(r'D:/lefttosolve/oma-research/sparse1024.npy').reshape((4,)*8)
A=A/np.linalg.norm(A)
S=(0,1,2,3,5); comp=[k for k in range(8) if k not in S]
M=A.transpose(list(S)+comp).reshape(1024,64)
print('M^dag M dev from I/64:',np.linalg.norm(M.conj().T@M-np.eye(64)/64))
W=8.0*M   # isometry: W^dag W = I
P=W@W.conj().T
print('P rank/trace:',np.trace(P).real, np.linalg.norm(P@P-P))
t0=time.time()
Pa=proj.proj_A(P)
print('proj_A(P) - P:',np.linalg.norm(Pa-P),' time',time.time()-t0)
print('constraint loss of P:',proj.constraint_loss(P))
t0=time.time(); Pr=proj.proj_R(P); print('proj_R(P)-P:',np.linalg.norm(Pr-P),' time',time.time()-t0)
# round-trip transform check on a random Hermitian matrix
rng=np.random.default_rng(0)
R=rng.standard_normal((1024,1024))+1j*rng.standard_normal((1024,1024)); R=(R+R.conj().T)/2
print('transform round trip:',np.linalg.norm(proj.from_coeffs(proj.pauli_coeffs(R))-R))
# constraint loss of a random Haar subspace
V=np.linalg.qr(rng.standard_normal((1024,64))+1j*rng.standard_normal((1024,64)))[0]
P0=V@V.conj().T
print('random Haar: constraint loss',proj.constraint_loss(P0))
t0=time.time(); L=proj.constraint_loss(P0); print('  eval time',time.time()-t0)
