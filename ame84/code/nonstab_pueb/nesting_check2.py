"""5-subset V_S structure of the 34/35 states (clean, tolerance-aware).

For each 5-subset S: M = flattening (1024 x 64), sv(M); rho_S = M M^dag.
If the three 3-party marginals are max mixed, M^dag M = I/64 so sv = 1/8 (x64),
rho_S = P_S/64, V_S = range(P_S).
V_S valid iff its five 4-party cuts are max mixed.
"""
import numpy as np
from itertools import combinations

subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
I4=np.eye(256)/256
five=list(combinations(range(8),5))
def flat(T,S,rows):
    comp=[k for k in range(8) if k not in S]
    return T.transpose(list(S)+comp).reshape(4**len(S),4**len(comp))

def analyse(name,T,tol):
    dev={}
    for S in subs:
        M=flat(T,S,4); rho=M@M.conj().T
        dev[S]=float(np.linalg.norm(rho-I4)**2)
    bad=[S for S in subs if dev[S]>tol]
    print(f'== {name}: 4-cut failures ({len(bad)}): {[(S,dev[S]*256) for S in bad]}')
    valid=0; invalid=[]; ranks=set(); svdev=0.0; nest_err=0.0
    for S in five:
        M=flat(T,S,5)
        sv=np.linalg.svd(M,compute_uv=False)
        ranks.add(int((sv>1e-9*sv.max()).sum()))
        svdev=max(svdev,float(np.max(np.abs(sv-0.125))))
        U_,s,Vh=np.linalg.svd(M)
        P=U_[:, :64]@U_[:, :64].conj().T
        def dv(U):
            comp=tuple(sorted(set(range(8))-set(U)))
            return dev[U] if U in dev else dev[comp]
        ok=all(dv(U)<tol for U in combinations(S,4))
        if ok:
            valid+=1
            # check Tr_{S\U} P_S = I_U/4 only for valid S
            P10=P.reshape((4,)*10); Sl=list(S)
            for U in combinations(S,4):
                keep=[Sl.index(p) for p in U]; rest=[i for i in range(5) if i not in keep]
                axes=keep+rest+[5+k for k in keep]+[5+r for r in rest]
                Qm=P10.transpose(*axes).reshape(4**4,4,4**4,4)
                Tr=np.einsum('arbr->ab',Qm)
                nest_err=max(nest_err,float(np.linalg.norm(Tr-np.eye(256)/4)))
        else:
            invalid.append(S)
    print(f'   sv ranks {sorted(ranks)}; max|sv-1/8|={svdev:.2e}')
    print(f'   valid {valid}/56; invalid: {[(S,[(U,round(dv(U)*256,6)) for U in combinations(S,4) if dv(U)>tol]) for S in invalid]}')
    print(f'   nesting identity error on valid S: {nest_err:.2e}')

if __name__=='__main__':
    A=np.load(r'D:/lefttosolve/oma-research/sparse1024.npy').reshape((4,)*8)
    A=A/np.linalg.norm(A)
    analyse('sparse1024',A,1e-18)
    import sys; sys.path.insert(0,r'D:/lefttosolve/oma-research')
    import ame_fullopt as AF
    B=AF.build_near(); B=B/np.linalg.norm(B)
    analyse('gate near-solution',B,1e-7)
