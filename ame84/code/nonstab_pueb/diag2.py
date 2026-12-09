"""Structure of the exact rank-64 support P at the failing cut of the sparse1024
state (jiyongparkphysics), and of the dominant 64-dim block of the gate state.

If P factorises over the four parties of the cut, four local-unitary images of
the state with orthogonal product supports repair the failing cut exactly:
  rho_i = P_i/64, P_i P_j = 0, sum P_i = I  =>  (1/2) sum |A_i> has rho = I/256.
"""
import numpy as np

subs = []
for S in __import__('itertools').combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs:
        subs.append(S)

def flat(T,S):
    comp=[k for k in range(8) if k not in S]
    return T.transpose(list(S)+comp).reshape(256,256)

def support64(M, r=64):
    U,s,Vh=np.linalg.svd(M)
    return U[:,:r], s

def analyse(name,T,S):
    M=flat(T,S); U,s=support64(M)
    P=U@U.conj().T
    print(f'== {name}, cut {S}: sv[:4]={s[:4]}, sv[{63}]={s[63]:.3e}, sv[{64}]={s[64]:.3e}')
    P8=P.reshape((4,)*8); Sl=list(S)
    # single-party marginals of the operator P on H_S (4 row parties, 4 col parties)
    for k,p in enumerate(S):
        rest=[i for i in range(4) if i!=k]
        # rows: party k then other row parties; cols: party k then other col parties
        T=P8.transpose(k, *rest, 4+k, *[4+i for i in rest]).reshape(4,64,4,64)
        Q=np.einsum('arbr->ab', T)
        ev=np.linalg.eigvalsh((Q+Q.conj().T)/2)
        ev=ev[np.abs(ev)>1e-10]
        print(f'   single-party marginal on party {p}: nonzero eigs {np.round(ev,6)}')
    # operator Schmidt across bipartitions of S
    for A,B in [((Sl[0],Sl[1]),(Sl[2],Sl[3])), ((Sl[0],),(Sl[1],Sl[2],Sl[3]))]:
        rA=[Sl.index(p) for p in A]; rB=[Sl.index(p) for p in B]
        dA=4**len(A); dB=4**len(B)
        T=P.reshape(dA,dB,dA,dB).transpose(0,2,1,3).reshape(dA*dA,dB*dB)
        sch=np.linalg.svd(T,compute_uv=False); pr=sch**2; pr=pr[pr>1e-14]
        print(f'   op-Schmidt across {A}|{B}: entropy={-np.sum(pr*np.log(pr)):.4f} rank={len(pr)} top={np.round(pr[:6],6)}')
    return P

if __name__=='__main__':
    Ssp=np.load(r'D:/lefttosolve/oma-research/sparse1024.npy').reshape((4,)*8)
    Ssp=Ssp/np.linalg.norm(Ssp)
    # find its failing cut
    best=max(((float(np.linalg.norm(flat(Ssp,S)@flat(Ssp,S).conj().T-np.eye(256)/256)**2),S) for S in subs))
    print('sparse worst',best)
    analyse('sparse1024',Ssp,best[1])

    import sys; sys.path.insert(0,r'D:/lefttosolve/oma-research')
    import ame_fullopt as A
    Tn=A.build_near()
    bestn=max(((float(np.linalg.norm(flat(Tn,S)@flat(Tn,S).conj().T-np.eye(256)/256)**2),S) for S in subs))
    print('near worst',bestn)
    analyse('near(dominant block)',Tn,bestn[1])
