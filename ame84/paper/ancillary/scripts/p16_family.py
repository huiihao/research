import numpy as np
# GF(4): 0,1,2=w,3=w^2 ; addition = XOR ; mult table
mul=[[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]]
def build_P():
    P=np.zeros((16,16))
    for x in range(4):
        for y in range(4):
            z=x^y; w=x^mul[2][y]
            P[x*4+y, z*4+w]=1.0
    return P
def tensor_from_P(P):
    # 4-leg tensor psi[x,y,z,w] = P[x*4+y, z*4+w]/4
    return (P/4.0).reshape((4,4,4,4))
def flatten(psi,pair):
    T=psi.reshape((4,4,4,4)); cc=[k for k in range(4) if k not in pair]
    return np.transpose(T,list(pair)+cc).reshape(16,16)
def ame_dev(psi):
    devs=[]
    for pair in [(0,1),(0,2),(0,3)]:
        M=flatten(psi,pair)
        devs.append(np.abs(M@M.conj().T-np.eye(16)/16).max())
    return max(devs)
def check_2unitary(P,tol=1e-12):
    # P is 16x16; check the three 2|2 flattenings of psi=P/4 are unitary
    psi=tensor_from_P(P)
    return ame_dev(psi)
def enphased(phases):
    """phases: dict {(row,col): theta} applied multiplicatively to P entries.
       Returns the 4-leg tensor."""
    P=build_P().astype(complex)
    for (a,b),th in phases.items():
        assert P[a,b]!=0, (a,b,'is not a nonzero entry')
        P[a,b]=P[a,b]*np.exp(1j*th)
    return tensor_from_P(P)
if __name__=='__main__':
    P=build_P()
    print('P is permutation:',np.all(P.sum(axis=0)==1) and np.all(P.sum(axis=1)==1),'nnz',int(P.sum()))
    print('AME dev of P/4:',check_2unitary(P))
    # nonzero entries
    nz=list(zip(*np.where(P!=0)))
    print('16 nonzero entries:',nz[:5],'...')
    rng=np.random.default_rng(0)
    for entry in [(0,0),nz[1],nz[7],nz[15]]:
        devs=[]
        for th in [0.3,1.1,2.7,4.0]:
            psi=enphased({entry:th})
            devs.append(ame_dev(psi))
        print('entry',entry,'max AME dev over random theta:',max(devs))
    # all-entry random phases
    rng=np.random.default_rng(1)
    worst=0
    for t in range(20):
        ph={(a,b):rng.uniform(0,2*np.pi) for (a,b) in nz}
        worst=max(worst,ame_dev(enphased(ph)))
    print('all 16 random phases: max AME dev over 20 samples:',worst)
    # 16x16 matrix unitarity and reshuffles for a random theta
    th=0.7; psi=enphased({(0,0):th})
    Pth=(psi*4.0).reshape(16,16)
    R=np.zeros((16,16))
    for a in range(4):
        for b in range(4):
            for c in range(4):
                for d in range(4):
                    R[a*4+c,b*4+d]=Pth[a*4+b,c*4+d]
    print('M unitary:',np.abs(Pth@Pth.conj().T-np.eye(16)).max(),' reshuffle unitary:',np.abs(R@R.conj().T-np.eye(16)).max())
