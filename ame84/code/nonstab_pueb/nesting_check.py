"""5-subset (rank-64, 4-uniform) subspaces V_S of the 34/35 states, and nesting.

For any pure 8-ququart state |Psi> and any 5-subset S, flatten S (1024) vs S^c (64):
   M = flattening,  rho_S = M M^dag,  rho_{S^c} = M^dag M.
If all 3-party marginals are I/64 (3-uniform), then M^dag M = I/64, so M M^dag
has rank 64 with all eigenvalues 1/64: rho_S = P_S/64, V_S = range(P_S).
V_S is 4-uniform iff the five 4-party cuts inside S are all max mixed.

The 34/35 states are 34/35 at 4-cuts; count valid 5-subsets, identify the invalid
ones, and check ranks/uniformity of every V_S.  Also verify the nesting identity
Tr_{S\\U} P_S = I_U/4 for every 4-subset U of S.
"""
import numpy as np
from itertools import combinations

subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
I4=np.eye(256)/256
five=list(combinations(range(8),5))

def flatten5(T,S):
    comp=[k for k in range(8) if k not in S]
    return T.transpose(list(S)+comp).reshape(4**5,4**3)

def cuts4_of(S):
    return [U for U in combinations(S,4)]

def analyse(name,T):
    dev={}
    for S in subs:
        M=T.transpose(list(S)+[k for k in range(8) if k not in S]).reshape(256,256)
        rho=M@M.conj().T
        dev[S]=float(np.linalg.norm(rho-I4)**2)
    bad=[S for S in subs if dev[S]>1e-18]
    print(f'== {name}: 4-cut failures {[(S,dev[S]*256) for S in bad]}')
    valid=0; invalid=[]
    ranks=[]; svdev=[]
    nest_err=0.0
    for S in five:
        M=flatten5(T,S)
        sv=np.linalg.svd(M,compute_uv=False)
        ranks.append(int((sv>1e-9*sv.max()).sum()))
        svdev.append(float(np.max(np.abs(sv-0.125))))
        U_,s,Vh=np.linalg.svd(M)
        P=U_[:, :64]@U_[:, :64].conj().T
        # 4-uniform: the five 4-cuts inside S
        def dv(U):
            comp=tuple(sorted(set(range(8))-set(U)))
            return dev[U] if U in dev else dev[comp]
        ok=all(dv(U)<1e-18 for U in cuts4_of(S))
        if ok: valid+=1
        else: invalid.append(S)
        # nesting identity: partial trace over S\U of P equals I/4 on U
        for U in cuts4_of(S):
            extra=list(set(S)-set(U))
            # P is an operator on 5 parties (rows) and 5 parties (cols)
            P10=P.reshape((4,)*10)
            # order: row parties S, col parties S
            Sl=list(S)
            keep=[Sl.index(p) for p in U]
            rest=[Sl.index(p) for p in extra]
            axes=keep+rest+[5+k_ for k_ in keep]+[5+r_ for r_ in rest]
            Q=P10.transpose(*axes).reshape(4**(2*len(keep)),4**(2*len(rest)))
            # partial trace over the rest indices (paired row/col)
            dU=4**len(keep); dR=4**len(rest)
            Qm=Q.reshape(dU,dR,dU,dR)
            Tr=np.einsum('arb r->ab',Qm) if False else np.einsum('arbr->ab',Qm)
            target=np.eye(dU)/4
            nest_err=max(nest_err,float(np.linalg.norm(Tr-target)))
    print(f'   V_S ranks: {sorted(set(ranks))}; max |sv-1/8| = {max(svdev):.2e}')
    print(f'   valid 5-subsets: {valid}/56; invalid: {invalid}')
    for S in invalid:
        bad4=[(U,dv(U)*256) for U in cuts4_of(S) if dv(U)>1e-18]
        print(f'      invalid {S}: bad 4-cuts {bad4}')
    print(f'   max nesting identity error Tr_(S-U)P_S = I/4: {nest_err:.2e}')
    return dev

if __name__=='__main__':
    A=np.load(r'D:/lefttosolve/oma-research/sparse1024.npy').reshape((4,)*8)
    A=A/np.linalg.norm(A)
    analyse('sparse1024',A)
    import sys; sys.path.insert(0,r'D:/lefttosolve/oma-research')
    import ame_fullopt as AF
    B=AF.build_near(); B=B/np.linalg.norm(B)
    analyse('gate near-solution',B)
