import numpy as np, itertools, sys, time
sys.path.insert(0, r'D:\lefttosolve\agents\mult_unitary')
from ame_lib import devs_T

# ---------- small Hadamard families (unnormalized, entries modulus 1) ----------
def F(n):
    w = np.exp(2j*np.pi/n)
    j = np.arange(n)
    return w**(j[:,None]*j[None,:])

def sylvester(n):
    H = np.ones((1,1),dtype=complex)
    while H.shape[0] < n:
        H = np.block([[H,H],[H,-H]])
    return H

def dita8(a,b,c,d):
    """D8^(4)(a,b,c,d) from Dita arXiv:0901.0982 Eq.(11); a,b,c,d on unit circle."""
    H = np.array([
      [1,1,1,1,1,1,1,1],
      [1, a*b, -a, a, -a*b, -1, b, -b],
      [1, a, a*c, -a, -a*c, -c, -1, c],
      [1, -a, a, a*d, -a*d, d, -d, -1],
      [1, -a, a, -a*d, a*d, -d, d, -1],
      [1, -a*b, -a, a, a*b, -1, -b, b],
      [1, a, -a*c, -a, a*c, c, -1, -c],
      [1, -1, -1, -1, -1, 1, 1, 1]], dtype=complex)
    return H

def phases(n, rng=None, phi=None):
    if phi is None:
        phi = rng.uniform(0, 2*np.pi, n)
    return np.exp(1j*phi)

# ---------- tensor product with bit partition ----------
def build_H(factors, partition, factor_perms=None, perm_col=None):
    """factors: list of unnormalized Hadamards; partition[f] = list of 8 bit positions
    occupied by factor f (row bits; same for columns unless perm_col given).
    factor_perms[f]: optional permutation of the factor indices (applied to rows & cols)."""
    sizes=[A.shape[0] for A in factors]
    assert sum(np.log2(sizes)) == 8 or np.prod(sizes)==256, (sizes, np.prod(sizes))
    H0 = factors[0]
    for A in factors[1:]:
        H0 = np.kron(H0, A)
    if factor_perms is not None:
        for f,p in enumerate(factor_perms):
            if p is not None:
                A = factors[f][np.ix_(p,p)]
                # rebuild H0 is easier: reconstruct the kron with permuted factor
    # rebuild with permuted factors if requested
    if factor_perms is not None:
        fs=[]
        for f,A in enumerate(factors):
            fs.append(A[np.ix_(factor_perms[f],factor_perms[f])] if factor_perms[f] is not None else A)
        H0 = fs[0]
        for A in fs[1:]: H0 = np.kron(H0, A)
    # standard bit sets: factor 0 occupies the highest bits
    hi=8; std_sets=[]
    for s in sizes:
        hi-=int(round(np.log2(s))); std_sets.append(list(range(hi,hi+int(round(np.log2(s))))))
    mapping={}
    for f in range(len(factors)):
        for pos,tgt in zip(std_sets[f], sorted(partition[f])):
            mapping[pos]=tgt
    assert sorted(mapping.values())==list(range(8)), (sizes,partition,mapping)
    def permidx(x, mp):
        y=0
        for src,dst in mp.items(): y |= ((x>>src)&1)<<dst
        return y
    P = np.array([permidx(x,mapping) for x in range(256)])
    if perm_col is None:
        return H0[np.ix_(P,P)]
    else:
        Pc = np.array([permidx(x,perm_col) for x in range(256)])
        return H0[np.ix_(P,Pc)]

def score_H(H):
    T = (np.asarray(H)/256.0).reshape((4,)*8)
    d = devs_T(T)
    return int((d<1e-10).sum()), float(d.sum()), float(d.max())

def partitions_into(sizes):
    """all labeled partitions of {0..7} into sets of the given sizes (factor order matters)."""
    bits=list(range(8))
    out=[]
    def rec(rem, idx, acc):
        if idx==len(sizes):
            if not rem: out.append([sorted(s) for s in acc])
            return
        for comb in itertools.combinations(rem, sizes[idx]):
            acc.append(list(comb))
            rec([x for x in rem if x not in comb], idx+1, acc)
            acc.pop()
    rec(bits,0,[])
    # dedupe permutations of equal-size factors: keep all for now (sizes may differ)
    return out

if __name__=='__main__':
    rng=np.random.default_rng(0)
    print("verify Dita O8 family (Eq.11) is a complex Hadamard for random torus parameters:", flush=True)
    for trial in range(5):
        a,b,c,d = phases(4,rng)
        H = dita8(a,b,c,d)
        err = np.linalg.norm(H@H.conj().T - 8*np.eye(8))
        print(f"  trial {trial}: ||H H^dag - 8I|| = {err:.3e}", flush=True)
    # bare tensor products, standard Kronecker alignment first
    F4o=F(4); H4o=sylvester(4); F8o=F(8); H8o=sylvester(8)
    print("\nbare tensor products with the standard Kronecker alignment:", flush=True)
    for nm, facs in [("F8xF8xF4",[F8o,F8o,F4o]),
                     ("H8xH8xH4",[H8o,H8o,H4o]),
                     ("F16xF16",[F(16),F(16)]),
                     ("H16xH16",[sylvester(16),sylvester(16)]),
                     ("F4xF4xF4xF4",[F4o]*4)]:
        sizes=[int(np.log2(A.shape[0])) for A in facs]
        part=[]; b=0
        # standard partition: consecutive bit blocks in factor order, high bits first
        pos=8
        for s in sizes:
            pos-=s; part.append(list(range(pos,pos+s)))
        H=build_H(facs,part)
        g,s,m=score_H(H)
        print(f"  {nm:22s} good {g:2d}/35 sumdev {s:.4f} maxdev {m:.4f}", flush=True)
