"""Exact stabilizer 4-uniform rank-64 subspaces and LU invariants.

Stabilizer construction: two commuting 5-ququart Pauli products g1,g2 such that
at every party the pair (g1_p,g2_p) is a generating pair of the ququart Pauli
group (2x2 matrix over Z4 invertible mod 2).  Then the 16 elements of <g1,g2>
are all full-weight, and P = (1/16) sum_s s is a rank-64 projector with
Tr_i P = I/4 for all i (4-uniform).
"""
import numpy as np
import proj

X=np.array([[1 if (a+1)%4==b else 0 for b in range(4)] for a in range(4)],dtype=complex)
Z=np.diag([1,1j,-1,-1j]).astype(complex)
P1=[np.linalg.matrix_power(X,a)@np.linalg.matrix_power(Z,b) for a in range(4) for b in range(4)]
def W(a,b): return P1[(a%4)*4+(b%4)]

def rand_invertible_z4(rng):
    while True:
        M=rng.integers(0,4,size=(2,2))
        det=(M[0,0]*M[1,1]-M[0,1]*M[1,0])%4
        if det%2==1: return M

def rand_stabilizer(rng):
    while True:
        Ms=[rand_invertible_z4(rng) for _ in range(5)]   # rows: (a_p,b_p) for g1 and g2
        # commutation sum_p (b_p a'_p - b'_p a_p) == 0 mod 4
        s=0
        for M in Ms:
            a,b=M[0]; ap,bp=M[1]
            s+= (b*ap - bp*a)
        if s%4!=0: continue
        return Ms

def pauli_product(coeffs):
    # coeffs[p] = (a,b); returns 1024x1024
    out=np.array([[1.0+0j]])
    for a,b in coeffs:
        out=np.kron(out,W(a,b))
    return out

def stabilizer_P(Ms):
    # Ms[p] rows (a_p,b_p) for g1 and g2; g_s = product over p of W(s·M_p)
    gs=[]
    for s in [(1,0),(0,1),(1,1),(1,2),(1,3),(2,1),(2,3),(3,1),(3,2),(3,3),(2,0),(0,2),(0,3),(3,0)]:
        pass
    # enumerate all 16 a,b in Z4^2
    P=np.zeros((1024,1024),dtype=complex)
    for a in range(4):
        for b in range(4):
            coeffs=[( (a*M[0,0]+b*M[1,0])%4, (a*M[0,1]+b*M[1,1])%4 ) for M in Ms]
            P+=pauli_product(coeffs)
    return P/16.0

def invariants(P):
    """LU invariants: spectra of all 2-party marginals of rho=P/64, and
    spectra of the partial transpose across 2|3 cuts."""
    rho=P/64.0
    out={}
    for i in range(5):
        for j in range(i+1,5):
            keep=[i,j]; rest=[k for k in range(5) if k not in keep]
            T=rho.reshape((4,)*5).transpose(*keep,*rest).reshape(16,-1)
            m=T@T.conj().T
            out[f'2marg_{i}{j}']=np.round(np.linalg.eigvalsh((m+m.conj().T)/2),10)
    for i in range(5):
        for j in range(i+1,5):
            keep=[i,j]; rest=[k for k in range(5) if k not in keep]
            T=rho.reshape((4,)*5).transpose(*keep,*rest).reshape(16,64)
            # partial transpose on the first (2-party) factor
            Tpt=T.reshape(4,4,64).transpose(1,0,2).reshape(16,64)
            Mpt=Tpt@Tpt.conj().T
            out[f'PT_{i}{j}']=np.round(np.linalg.eigvalsh((Mpt+Mpt.conj().T)/2),10)
    return out

if __name__=='__main__':
    rng=np.random.default_rng(0)
    Ms=rand_stabilizer(rng)
    print('generator matrices:')
    for M in Ms: print(M)
    P=stabilizer_P(Ms)
    print('rank (trace):',np.trace(P).real,' projector dev:',np.linalg.norm(P@P-P))
    print('constraint loss:',proj.constraint_loss(P))
    print('Tr_i P - I/4 norms:',[round(np.linalg.norm(P.reshape((4,)*10).transpose(k,*[i for i in range(5) if i!=k],5+k,
          *[5+i for i in range(5) if i!=k]).reshape(256*4,256*4)[:256,:256]*0),0) for k in []])
    # verify the 4 marginals directly
    for k in range(5):
        rest=[i for i in range(5) if i!=k]
        T=pauli_product([(0,0)]*5)  # dummy
    # direct partial trace
    R=P.reshape((4,)*10)
    for k in range(5):
        rest=[i for i in range(5) if i!=k]
        Q=R.transpose(k,*rest,5+k,*[5+i for i in rest]).reshape(4,256,4,256)
        Tr=np.einsum('arbr->ab',Q)
        print(f'  Tr_{k} P - I/4:',np.linalg.norm(Tr-np.eye(4)/4))
    np.save(r'D:/lefttosolve/agents/nonstab_pueb/global/P_stab0.npy',P)
    np.save(r'D:/lefttosolve/agents/nonstab_pueb/global/Ms_stab0.npy',np.array(Ms))
    inv=invariants(P)
    for k,v in list(inv.items())[:4]: print(k,v[:4])
