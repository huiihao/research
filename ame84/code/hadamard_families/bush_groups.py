"""
Variants of the Kharaghani Bush-type construction of order 256.

General fact (derived and verified here): the block index set can be ANY group G
of order m=16.  With a normalized Hadamard K of order m (row e = all +1) and a
bijection G -> rows of K mapping identity to row 0,
    H[(g,a),(h,b)] = K[h g^{-1}, a] * K[h g^{-1}, b]
is a Bush-type Hadamard matrix of order m^2 = 256 (diagonal blocks J, off-diagonal
zero row/col sums).  G = Z_16 gives Kharaghani's cyclic construction.

Different groups (up to isomorphism) and different row labellings give different
matrices.  We test the 5 abelian groups of order 16 plus D16 and Q16.
"""
import time
import numpy as np
import core
from bush import normalize_first_row, check_bush


def perm_parity(n):
    return None


def build_group_bush(K, elements, mul, inv):
    """elements: list of hashable group elements, elements[0] = identity.
       K: normalized Hadamard, row i is used for group element elements[i]."""
    m = len(elements)
    idx = {e: i for i, e in enumerate(elements)}
    assert len(idx) == m
    H = np.zeros((m * m, m * m), dtype=np.int64)
    for gi, g in enumerate(elements):
        ig = inv(g)
        for hi, h in enumerate(elements):
            k = mul(h, ig)
            r = K[idx[k]]
            H[gi * m:(gi + 1) * m, hi * m:(hi + 1) * m] = np.outer(r, r)
    return H


# ---- group definitions (order 16) ----------------------------------------
def make_z16():
    els = list(range(16))
    return els, (lambda a, b: (a + b) % 16), (lambda a: (-a) % 16)


def make_abelian(mods, names=None):
    """Direct product of cyclic groups with the given moduli."""
    import itertools
    els = list(itertools.product(*[range(q) for q in mods]))
    def add(a, b):
        return tuple((x + y) % q for x, y, q in zip(a, b, mods))
    def neg(a):
        return tuple((-x) % q for x, q in zip(a, mods))
    return els, add, neg


def make_d16():
    # elements (k,e) = r^k s^e, r^8=s^2=1, s r s = r^{-1}
    import itertools
    els = [(k, e) for e in range(2) for k in range(8)]
    def mul(a, b):
        k, e = a; l, d = b
        return ((k + (-1) ** e * l) % 8, (e + d) % 2)
    def inv(a):
        k, e = a
        return ((-(-1) ** e * k) % 8, e)
    return els, mul, inv


def make_q16():
    import itertools
    els = [(k, e) for e in range(2) for k in range(8)]
    def mul(a, b):
        k, e = a; l, d = b
        s = e + d
        return ((k + (-1) ** e * l + (4 if s == 2 else 0)) % 8, s % 2)
    def inv(a):
        k, e = a
        if e == 0:
            return ((-k) % 8, 0)
        return ((k + 4) % 8, 1)
    return els, mul, inv


def make_sd16():
    # semidihedral: r^8=s^2=1, s r s = r^3 ; elements r^k s^e
    els = [(k, e) for e in range(2) for k in range(8)]
    def mul(a, b):
        k, e = a; l, d = b
        # (r^k s^e)(r^l s^d) = r^k (s^e r^l s^e) s^{e+d}
        # s^0 r^l = r^l ; s r^l s = r^{3 l}
        m = l if e == 0 else (3 * l) % 8
        return ((k + m) % 8, (e + d) % 2)
    def inv(a):
        k, e = a
        # inverse of r^k s^e: s^e r^{-k} s^e *? solve (k,e)*(l,d)=(0,0)
        # e=0: l=-k,d=0
        if e == 0:
            return ((-k) % 8, 0)
        # (k,1)*(l,1) = (k + 3l, 0) = (0,0) -> 3l = -k -> l = -k*3^{-1}; 3^{-1}=3 mod 8
        return ((-3 * k) % 8, 1)
    return els, mul, inv


def make_modular16():
    # M16 = <r,s | r^8=s^2=1, s r s = r^{5}>  (order 16 modular group)
    els = [(k, e) for e in range(2) for k in range(8)]
    def mul(a, b):
        k, e = a; l, d = b
        m = l if e == 0 else (5 * l) % 8
        return ((k + m) % 8, (e + d) % 2)
    def inv(a):
        k, e = a
        if e == 0:
            return ((-k) % 8, 0)
        # (k,1)*(l,1) = (k + 5l,0) -> l = -k * 5^{-1}; 5*5=25=1 mod 8
        return ((-5 * k) % 8, 1)
    return els, mul, inv


def sanity_group(mul, inv, els):
    e = els[0]
    ok = all(mul(e, x) == x and mul(x, e) == x for x in els)
    ok &= all(mul(x, inv(x)) == e and mul(inv(x), x) == e for x in els)
    ok &= all(mul(mul(a, b), c) == mul(a, mul(b, c)) for a in els for b in els for c in els)
    return ok


if __name__ == '__main__':
    K = normalize_first_row(core.sylvester_hadamard(16))
    groups = [
        ("Z16", make_z16()),
        ("Z8xZ2", make_abelian([8, 2])),
        ("Z4xZ4", make_abelian([4, 4])),
        ("Z4xZ2xZ2", make_abelian([4, 2, 2])),
        ("Z2^4", make_abelian([2, 2, 2, 2])),
        ("D16", make_d16()),
        ("Q16", make_q16()),
        ("SD16", make_sd16()),
        ("M16", make_modular16()),
    ]
    for name, (els, mul, inv) in groups:
        assert sanity_group(mul, inv, els), f"{name}: not a group"
        print(f"[group {name}: {len(els)} elements, group axioms OK]")
        t0 = time.time()
        H = build_group_bush(K, els, mul, inv)
        chk = check_bush(H, 16)
        assert chk['hadamard_exact'] and chk['diag_blocks_J'] and chk['offdiag_zero_sums'], (name, chk)
        core.summarize(H, f"Bush(group={name}, K=Sylvester H16)")
        print(f"    time {time.time()-t0:.2f}s")
