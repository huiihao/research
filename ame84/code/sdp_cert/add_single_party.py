"""
Add the 3-copy single-party rectangle constraint to the level-3 linear system:
  Tr_{other parties} Gamma_3 = (I_d/d)^{x3}  for every party (valid: rho_p=I/d).
In the S_n-invariant algebra this is 6 linear equations on c (blocks of the
group-algebra element: trivial=1/d^3, sign=1/d^3, standard=I_2/d^3).
"""
import numpy as np
from math import comb
from level3_linear import monomials, CYC

def perms(): return [(0,1,2),(1,0,2),(2,1,0),(0,2,1),(2,0,1),(1,2,0)]
def sign_of(p):
    inv=sum(1 for i in range(3) for j in range(i+1,3) if p[i]>p[j]); return (-1)**inv
def std_rep():
    u1=np.array([1,-1,0])/np.sqrt(2); u2=np.array([1,1,-2])/np.sqrt(6); U=np.column_stack([u1,u2])
    reps={}
    for i,p in enumerate(perms()):
        P=np.zeros((3,3))
        for a in range(3): P[p[a],a]=1.0
        reps[i]=U.T@P@U
    return reps
def poly_mul(p,q,n):
    r={}
    for e1,v1 in p.items():
        for e2,v2 in q.items():
            e=tuple(a+b for a,b in zip(e1,e2))
            if sum(e)<=n:
                prod=np.kron(v1,v2)
                r[e]=r.get(e,0)+prod
    return r
def poly_pow(p,m,n):
    r={tuple([0]*6):np.array([[1.0]])}
    for _ in range(m): r=poly_mul(r,p,n)
    return r
def one(j): return tuple(1 if i==j else 0 for i in range(6))

def single_party_rows(n,d):
    ms=monomials(n); idx={m:i for i,m in enumerate(ms)}; N=len(ms)
    reps=std_rep()
    # scalar factor for other parties: sum_g d^{c(g)} x_g
    H={one(j): np.array([[float(d**CYC[j])]]) for j in range(6)}
    Hpow=poly_pow(H,n-1,n)
    rows=[]; rhs=[]
    # trivial block: sum_g x_g
    for lam,rhsval in [('triv',1.0/d**3),('sign',1.0/d**3),('std',None)]:
        if lam=='triv': P={one(j):np.array([[1.0]]) for j in range(6)}
        elif lam=='sign': P={one(j):np.array([[float(sign_of(perms()[j]))]]) for j in range(6)}
        else: P={one(j):reps[j] for j in range(6)}
        poly=poly_mul(P,Hpow,n)
        poly={m:v for m,v in poly.items() if sum(m)==n}
        dim=list(poly.values())[0].shape[0]
        target=np.eye(dim)/d**3 if lam!='std' else np.eye(2)/d**3
        for a in range(dim):
            for b in range(dim):
                row=np.zeros(N)
                for m,mat in poly.items(): row[idx[m]]=mat[a,b]
                rows.append(row); rhs.append(target[a,b])
    return np.array(rows), np.array(rhs), ms

if __name__=='__main__':
    R,b,ms=single_party_rows(8,4)
    print('single-party rectangle rows:',R.shape,'rhs:',b.reshape(-1))
    print('nonzero rows:',np.sum(np.abs(R).sum(axis=1)>0))
