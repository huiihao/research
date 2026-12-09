import itertools, sys
# F4 arithmetic: 0,1,2,3 with addition = XOR; multiplication table
mul4=[[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]]
def mul(a,b): return mul4[a][b]
def inv(a): return {1:1,2:3,3:2}[a]
def add(a,b): return a^b
NZ=[1,2,3]

def csp(k, m=3, verbose=False):
    """Exhaustively search F2-linear maps Phi: F4^k -> F4^m such that
       wt(x)+wt(Phi(x)) >= m+1 for all nonzero x (MDS: n=k+m, d=m+1).
       Normalization: a[0][c]=1 for all c, a[i][0]=1 for all i>=1.
       Types: eps_{i,c}=lam_i*eps_c mod 3, lam_0=1, eps_c,lam_i in {1,2}.
       Returns list of solutions (lam, eps, a-matrix)."""
    sols=[]
    # type cases: lam[0]=1; eps in {1,2}^m; lam[1..k-1] in {1,2}
    for eps in itertools.product([1,2],repeat=m):
        for lam_tail in itertools.product([1,2],repeat=k-1):
            lam=[1]+list(lam_tail)
            # normalize a[0][c]=1, a[i][0]=1 for i>=1; free entries a[i][c], i=1..k-1, c=1..m-1
            nfree=(k-1)*(m-1)
            # expected exponent of alpha in y_i(alpha)_c: 1 if lam_i==eps_c else 2
            for vals in itertools.product(NZ,repeat=nfree):
                a=[[1]*m for _ in range(k)]
                idx=0
                for i in range(1,k):
                    for c in range(1,m):
                        a[i][c]=vals[idx]; idx+=1
                # condition B: for each pair i<j, the m values b_c pairwise distinct
                ok=True
                for i in range(k):
                    for j in range(i+1,k):
                        bs=[]
                        for c in range(m):
                            e = 1 if lam[j]==eps[c] else 2
                            base=mul(a[i][c],inv(a[j][c]))
                            bs.append(base if e==1 else mul(base,base))
                        if len(set(bs))<m: ok=False; break
                    if not ok: break
                if not ok: continue
                # condition C: triples
                for tri in itertools.combinations(range(k),3):
                    bad=False
                    for coeffs in itertools.product(NZ,repeat=3):
                        s=[0]*m
                        for c in range(m):
                            x=0
                            for idx2,(t,co) in enumerate(zip(tri,coeffs)):
                                e = 1 if lam[t]==eps[c] else 2
                                pw = co if e==1 else mul(co,co)
                                x=add(x,mul(a[t][c],pw))
                            s[c]=x
                        if s==[0]*m:
                            bad=True; break
                    if bad: ok=False; break
                if ok:
                    sols.append((tuple(eps),tuple(lam),[row[:] for row in a]))
                    if verbose: print('SOLUTION',eps,lam,a)
    return sols

def reconstruct_code(sol,k,m=3):
    eps,lam,a=sol
    # code C = {(x, Phi(x))}: enumerate 4^k info vectors, compute Phi
    C=[]
    for x in itertools.product(range(4),repeat=k):
        phi=[]
        for c in range(m):
            s=0
            for i in range(k):
                e = 1 if lam[i]==eps[c] else 2
                pw = x[i] if e==1 else mul(x[i],x[i])
                s=add(s,mul(a[i][c],pw))
            phi.append(s)
        C.append(tuple(x)+tuple(phi))
    return C

def min_dist(C):
    return min(sum(1 for t in c if t!=0) for c in C if any(c))

if __name__=='__main__':
    mode=sys.argv[1] if len(sys.argv)>1 else 'n6check'
    if mode=='n6check':
        # validation: known [6,3,4]_4 MDS code with G=[I_3|A], A superregular
        # columns of A: c_i = (1, x_i, x_i^2) with x=(1,2,3) (1,omega,omega^2)
        xs=[1,2,3]
        A=[[1 for _ in range(3)],[xs[i] for i in range(3)],[mul(xs[i],xs[i]) for i in range(3)]]
        # A[c][i]
        C=[]
        for x in itertools.product(range(4),repeat=3):
            y=[0,0,0]
            for c in range(3):
                s=0
                for i in range(3): s=add(s,mul(A[c][i],x[i]))
                y[c]=s
            C.append(tuple(x)+tuple(y))
        print('known [6,3,4]_4 code: size',len(C),'min distance',min_dist(C))
        print('A=',A)
        # does it satisfy the CSP-form conditions with lam all 1, eps all 1?
        sols=csp(3,m=3)
        print('CSP n=6,k=3 solutions found:',len(sols))
        # check our known code appears (up to normalization): print first few solution a-matrices
        for s in sols[:5]: print('  ',s[0],s[1],s[2])
    else:
        sols=csp(4,m=3,verbose=True)
        print('CSP n=7,k=4: number of solutions =',len(sols))
        for s in sols[:10]:
            C=reconstruct_code(s,4,m=3)
            print('solution min distance',min_dist(C),'a=',s[2],'lam',s[1],'eps',s[0])
