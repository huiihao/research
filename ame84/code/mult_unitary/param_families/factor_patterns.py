import numpy as np, itertools, sys, time
sys.path.insert(0, r'D:\lefttosolve\agents\mult_unitary')
from ame_lib import devs_T
from families import F, sylvester, dita8, build_H

def resh(A, T):
    """A: order 16 (or 2^m) Hadamard as 2m-bit tensor; T: set of bit positions for rows.
    Returns the reshuffling matrix."""
    m=4; n=1<<(2*m)
    idx=np.arange(n)
    rbits=np.array([(idx>>i)&1 for i in range(2*m)])   # 2m x n
    # row bits = original first m bits? A is indexed row=(bits 0..m-1)?? We treat the 2m bits as
    # [row bits 0..m-1, col bits m..2m-1].
    T=sorted(T); Tc=[i for i in range(2*m) if i not in T]
    # build index maps for the reshuffled matrix: rows indexed by bits T, cols by Tc
    # For each original row r (m bits) and col c (m bits), the full 2m-bit index is (r bits, c bits).
    # Reshuffle entries A[r,c] into M[pattern on T, pattern on Tc].
    A2=A.reshape((1<<m,1<<m))  # row, col
    dimT=1<<len(T); dimTc=1<<len(Tc)
    M=np.zeros((dimT,dimTc),dtype=complex)
    for r in range(1<<m):
        for c in range(1<<m):
            full=[(r>>i)&1 for i in range(m)]+[(c>>i)&1 for i in range(m)]
            it=sum(full[b]<<k for k,b in enumerate(T))
            ic=sum(full[b]<<k for k,b in enumerate(Tc))
            M[it,ic]=A2[r,c]
    return M

def pattern_good_count(A):
    m=4; bits=list(range(2*m))
    good=[]
    for T in itertools.combinations(bits, m):
        M=resh(A,set(T))
        d=np.linalg.norm(M@M.conj().T - M.shape[1]*np.eye(M.shape[0]))
        if d<1e-10: good.append(T)
    return good

t0=time.time()
F16=F(16); H16=sylvester(16); F4=sylvester(4); F4c=F(4)
tests={"F16":F16, "Sylvester H16":H16, "F4_tensor_F4":np.kron(F4c,F4c),
       "H4_tensor_H4":np.kron(F4,F4), "D8(a) x H2":np.kron(dita8(*np.exp(1j*np.array([0.3,0.7,1.1,1.9]))), sylvester(2))}
for nm,A in tests.items():
    # verify A is a Hadamard
    err=np.linalg.norm(A@A.conj().T-16*np.eye(16))
    good=pattern_good_count(A)
    print(f"{nm:18s} Hadamard err {err:.2e}; good 4|4 patterns {len(good)//2}/35 (unordered)", flush=True)
print(f"time {time.time()-t0:.1f}s", flush=True)

# Build the [16,16] one-bit-per-party tensor products and compare
part=[frozenset({0,2,4,6}), frozenset({1,3,5,7})]
for nm,(A,B) in {"F16 x F16":(F16,F16), "H16 x H16":(H16,H16),
                 "F16 x H16":(F16,H16)}.items():
    H=build_H([A,B], part)
    T=(H/256.0).reshape((4,)*8)
    d=devs_T(T)
    print(f"[16,16] one-bit-per-party {nm:16s}: good {int((d<1e-10).sum())}/35 sumdev {d.sum():.4f}", flush=True)
