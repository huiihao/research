import numpy as np
# Stabilizer basis S in F2^{20}: 5 ququarts x (X1,X2,Z1,Z2)
S=np.load('D:/lefttosolve/agents/tensor_code/stab_V_basis.npy')  # shape (4,20)
I2=np.eye(2,dtype=complex); X=np.array([[0,1],[1,0]],dtype=complex)
Z=np.array([[1,0],[0,-1]],dtype=complex); Y=np.array([[0,-1j],[1j,0]],dtype=complex)
def pauli10(g):
    ops=[]
    for q in range(10):
        i=q//2; sub=q%2
        x=int(g[4*i+sub]); z=int(g[4*i+2+sub])
        ops.append({(0,0):I2,(1,0):X,(0,1):Z,(1,1):Y}[(x,z)])
    M=np.array([[1.0+0j]])
    for O in ops: M=np.kron(M,O)
    return M
Gs=[pauli10(g) for g in S]
assert all(np.allclose(G@G,np.eye(1024)) for G in Gs)
assert all(np.allclose(Gs[a]@Gs[b],Gs[b]@Gs[a]) for a in range(4) for b in range(4))
P=np.eye(1024,dtype=complex)
for G in Gs: P=P@((np.eye(1024)+G)/2)
assert np.allclose(P@P,P) and abs(np.trace(P)-64)<1e-8
T=P.reshape((4,)*10)
for i in range(5):
    axes=[i,5+i]+[a for a in range(10) if a not in (i,5+i)]
    rho=np.einsum('aax->x',np.transpose(T,axes).reshape(4,4,-1)).reshape(256,256)
    assert np.allclose(rho,np.eye(256)/4), i
print('VERIFIED: Pauli-stabilizer 4-uniform rank-64 subspace of (C^4)^otimes5')
print('  P^2=P, rank 64, Tr_i P = I_256/4 exactly for all five parties i=0..4')
# readable generators: 10-char strings over IXYZ, qubits 0..9
sym={(0,0):'I',(1,0):'X',(0,1):'Z',(1,1):'Y'}
for k,g in enumerate(S):
    s=''.join(sym[(int(g[4*(q//2)+(q%2)]),int(g[4*(q//2)+2+(q%2)]))] for q in range(10))
    print('G%d = %s'%(k,s))
