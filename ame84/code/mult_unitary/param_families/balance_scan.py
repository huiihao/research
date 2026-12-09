import numpy as np, itertools, sys, time
sys.path.insert(0, r'D:\lefttosolve\agents\mult_unitary')
from ame_lib import devs_T

CUTS4 = [S for S in itertools.combinations(range(8),4)]

def bits_of_party(p):
    """party p -> its two bit positions in the 16-bit (8 row bits + 8 col bits) index."""
    if p < 4:
        return [2*p, 2*p+1]          # row bits 0..7
    else:
        q = p-4
        return [8+2*q, 8+2*q+1]      # column bits 0..7 offset by 8

def shiftC(Csets):
    """convert column-index bit sets (0..7) to the 16-bit positions (8..15)."""
    return [frozenset(8+i for i in c) for c in Csets]

def balance_count(structure, Rsets, Csets):
    """structure: list of k_f; Rsets/Csets: bit-position sets in the 16-bit indexing (row 0..7, col 8..15)."""
    ncuts=0; good=[]
    for S in CUTS4:
        sbits=set()
        for p in S: sbits.update(bits_of_party(p))
        ok=True
        for f,k in enumerate(structure):
            nb = len(sbits & Rsets[f]) + len(sbits & Csets[f])
            if nb != k: ok=False; break
        if ok: ncuts+=1; good.append(S)
    return ncuts, good

def partitions(bits, sizes):
    bits=list(bits); out=[]
    def rec(rem, idx, acc):
        if idx==len(sizes):
            if not rem: out.append([frozenset(s) for s in acc])
            return
        for comb in itertools.combinations(rem, sizes[idx]):
            acc.append(comb)
            rec([x for x in rem if x not in comb], idx+1, acc)
            acc.pop()
    rec(bits,0,[])
    return out

def standard_partition(sizes):
    """standard Kronecker: factor 0 occupies the highest bits."""
    hi=8; out=[]
    for s in sizes:
        hi-=s; out.append(frozenset(range(hi,hi+s)))
    return out

print("=== balance-count necessary condition (every factor split exactly in half by every cut) ===")
# 1) standard alignments
for sizes in [[3,3,2],[4,4],[2,2,2,2],[3,2,3]]:
    part=standard_partition(sizes)
    n,good=balance_count(sizes, part, shiftC(part))
    print(f"standard {sizes}: balanced cuts {n}/35", flush=True)

# 2) [16,16] one-bit-per-party alignment: R1 = {0,2,4,6}, C1={0,2,4,6}
R1=frozenset({0,2,4,6}); C1=frozenset({8,10,12,14})
R2=frozenset({1,3,5,7}); C2=frozenset({9,11,13,15})
n,good=balance_count([4,4],[R1,R2],[C1,C2])
print(f"[16,16] one-bit-per-party: balanced cuts {n}/35", flush=True)

# 3) full scan of [16,16] alignments: row partition 4+4, col partition 4+4
rowparts=[]
for comb in itertools.combinations(range(8),4):
    rowparts.append((frozenset(comb), frozenset(set(range(8))-set(comb))))
colparts=rowparts
cnt={}
best=0; bestcfg=None
for rp in rowparts:
    for cp in colparts:
        n,_=balance_count([4,4], list(rp), shiftC(list(cp)))
        cnt[n]=cnt.get(n,0)+1
        if n>best: best=n; bestcfg=(rp,cp)
print("[16,16] all alignments: distribution of balanced-cut counts:", dict(sorted(cnt.items())), flush=True)
print("  max:",best, flush=True)

# 4) full scan of [3,3,2] alignments (row partition 3+3+2, col partition 3+3+2) - sample and exhaustive
rparts=[]
for first in itertools.combinations(range(8),3):
    rem=[x for x in range(8) if x not in first]
    for second in itertools.combinations(rem,3):
        third=tuple(sorted(set(rem)-set(second)))
        # labeled factors; keep factor order as given
        rparts.append((frozenset(first),frozenset(second),frozenset(third)))
print("number of row partitions for [3,3,2]:",len(rparts), flush=True)
cnt={}; best=0
for rp in rparts:
    for cp in rparts:
        n,_=balance_count([3,3,2], list(rp), shiftC(list(cp)))
        cnt[n]=cnt.get(n,0)+1
        if n>best: best=n
print("[3,3,2] all row/col alignments: balanced-cut distribution:", dict(sorted(cnt.items())), flush=True)
print("  max:",best, flush=True)

# 5) full scan of [2,2,2,2] alignments: row/col partitions into four 2-sets
def partitions_into_pairs(bits):
    bits=list(bits)
    if not bits: return [()]
    a=bits[0]; out=[]
    for i in range(1,len(bits)):
        b=bits[i]; rest=[x for x in bits[1:] if x!=b]
        for p in partitions_into_pairs(rest):
            out.append(((a,b),)+p)
    return out
pairparts=partitions_into_pairs(range(8))
print("number of pair partitions:",len(pairparts), flush=True)
cnt={}; best=0
for rp in pairparts:
    for cp in pairparts:
        n,_=balance_count([2,2,2,2], [frozenset(x) for x in rp], shiftC([frozenset(x) for x in cp]))
        cnt[n]=cnt.get(n,0)+1
        if n>best: best=n
print("[2,2,2,2] all alignments: balanced-cut distribution:", dict(sorted(cnt.items())), " max:",best, flush=True)
