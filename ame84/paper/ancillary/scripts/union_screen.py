# -*- coding: utf-8 -*-
"""Exact screen for L=2 union-stabilizer states preserving all flat cuts.

For a base graph state |G> with a flat (max-entangled) 4-cut A, the marginal of
|psi> = alpha|G> + beta W|G> is

    rho_A = (1/256) [ I + 2 Re(alpha* beta (-i)^{k_A}) P_A ],

where W|G> = u_2|G>, u_2 = W s(delta) is a Pauli supported only on A
(s(delta) in the stabilizer restricts to delta = W_B on B = A^c), and
u_2 = i^{k_A} P_A with P_A Hermitian Pauli.  Hence rho_A is flat iff the phase
of alpha*beta is chosen so that Re(alpha*beta (-i)^{k_A}) = 0; for one alpha to
work on all flat cuts, all k_A must have the same parity.

This script computes k_A exactly for candidate words W, screens large word
families, and for passing words scans the magnitude ratio t = |beta/alpha| to
find the failing-cut rank (L=2 allows rank <= 64 -> best possible 3/256).
"""
import numpy as np
import torch
import time

torch.set_default_dtype(torch.float64)
try:
    torch.set_num_threads(2)
except Exception:
    pass
import union_stab as U

G = np.load('D:/lefttosolve/oma-research/site_gf4_graph_G.npy')
psiG = U.graph_psi(G)
d0 = U.devs_from_psi(torch.tensor(psiG)).detach().numpy()
flat = [S for i, S in enumerate(U.subs) if d0[i] < 1e-9]
fail = [S for i, S in enumerate(U.subs) if d0[i] > 1e-9]
print('flat cuts %d, failing %s' % (len(flat), fail), flush=True)

# stabilizer generators of the graph state: K_i = X_i prod_{j~i} Z_j
gen = []
for i in range(16):
    a = 1 << i
    b = 0
    for j in range(16):
        if G[i, j]:
            b |= 1 << j
    gen.append((a, b, 0))


def mul(P, Q):
    a, b, p = P
    c, d, q = Q
    return (a ^ c, b ^ d, (p + q + 2 * (b & c).bit_count()) % 4)


def rev16(x):
    """Map G-qubit mask (bit q = G-qubit q) to the index bit mask used by
    union_stab.word_psi (bit k = tensor axis 15-k)."""
    return int('{:016b}'.format(x)[::-1], 2)


def restrict(a, b, qubits):
    aa = bb = 0
    for k, q in enumerate(qubits):
        if (a >> q) & 1:
            aa |= 1 << k
        if (b >> q) & 1:
            bb |= 1 << k
    return aa | (bb << 8)


def inv_gf2(M):
    n = 16
    A = np.concatenate([M.astype(np.uint8) % 2, np.eye(n, dtype=np.uint8)], axis=1)
    r = 0
    for col in range(n):
        piv = None
        for rr in range(r, n):
            if A[rr, col]:
                piv = rr
                break
        if piv is None:
            return None
        A[[r, piv]] = A[[piv, r]]
        for rr in range(n):
            if rr != r and A[rr, col]:
                A[rr] ^= A[r]
        r += 1
    return A[:, n:] % 2


# S membership by enumeration (2^16 elements)
Sset = {(0, 0)}
for (a, b, p) in gen:
    Sset |= {(x ^ a, y ^ b) for (x, y) in Sset}
print('|S| =', len(Sset), flush=True)

cutdata = []
for S in flat:
    Aq = []
    for p in S:
        Aq += [2 * p, 2 * p + 1]
    Bq = [q for q in range(16) if q not in Aq]
    M = np.array([[ (restrict(a, b, Bq) >> k) & 1 for k in range(16)]
                  for (a, b, p) in gen], dtype=np.uint8)
    Minv = inv_gf2(M.T)  # c -> c^T M = delta, so c = (M^T)^{-1} delta
    assert Minv is not None, S
    cutdata.append((Bq, Minv))


def phase_parity(a, b):
    par = None
    for (Bq, Minv) in cutdata:
        delta = restrict(a, b, Bq)
        v = np.array([(delta >> k) & 1 for k in range(16)], dtype=np.uint8)
        c = (Minv @ v) % 2
        s = (0, 0, 0)
        for i in range(16):
            if c[i]:
                s = mul(s, gen[i])
        u = mul((a, b, 0), s)
        assert restrict(u[0], u[1], Bq) == 0
        # flatness sign: u = i^p X^au Z^bu; its Hermiticity parity is
        # sigma = p + (au.bu) mod 2.  sigma=0 -> Re(c)=0 (phi=pi/2);
        # sigma=1 -> Im(c)=0 (phi=0 mod pi).
        sigma = (u[2] + ((u[0] & u[1]).bit_count() % 2)) & 1
        if par is None:
            par = sigma
        elif par != sigma:
            return None
    return par


def fail_rank(a, b, par, nt=41):
    """Scan t=|beta/alpha| with the fixed relative phase; return best failing
    cut (dev, rank) and the t achieving it."""
    # alpha=1, beta = t * exp(i phi), phi = (1-k) pi/2 (mod pi), k=par
    phi = (1 - par) * np.pi / 2.0
    U0 = fail[0]
    c = [k for k in range(8) if k not in U0]
    best = (1e9, None, 0)
    w1 = torch.tensor(U.word_psi(psiG, 0, 0))
    w2 = torch.tensor(U.word_psi(psiG, rev16(a), rev16(b)))
    for t in np.concatenate([np.linspace(0, 1, nt), np.linspace(1.05, 4, nt)]):
        psi = w1 + t * np.exp(1j * phi) * w2
        psi = psi / psi.norm()
        T = psi.reshape((2,) * 16).reshape((4,) * 8)
        M = T.permute(*U0, *c).reshape(256, 256)
        rho = M @ M.conj().T
        dev = float(((rho - U.I256).conj() * (rho - U.I256)).sum().real)
        if dev < best[0]:
            sv = torch.linalg.svdvals(M)
            rank = int((sv > 1e-6).sum())
            best = (dev, rank, t)
    return best


def main():
    t0 = time.time()
    rng = np.random.default_rng(4242)
    cands = []
    # single-qubit words
    for q in range(16):
        cands.append((1 << q, 0))
        cands.append((0, 1 << q))
        cands.append((1 << q, 1 << q))
    # two-qubit words (all 15 Pauli types per pair)
    for q1 in range(16):
        for q2 in range(q1 + 1, 16):
            for aa in range(4):
                for bb in range(4):
                    if aa == 0 and bb == 0:
                        continue
                    a = ((aa & 1) << q1) | ((aa >> 1 & 1) << q2)
                    b = ((bb & 1) << q1) | ((bb >> 1 & 1) << q2)
                    cands.append((a, b))
    # random words with support 3..8 qubits
    for _ in range(4000):
        k = int(rng.integers(3, 9))
        qs = rng.choice(16, size=k, replace=False)
        a = b = 0
        for q in qs:
            if rng.integers(2):
                a |= 1 << int(q)
            if rng.integers(2):
                b |= 1 << int(q)
        if a == 0 and b == 0:
            a = 1 << int(qs[0])
        cands.append((a, b))
    seen = set()
    uniq = []
    for (a, b) in cands:
        if (a, b) in seen or (a, b) == (0, 0):
            continue
        seen.add((a, b))
        uniq.append((a, b))
    print('candidates', len(uniq), flush=True)
    passers = []
    for idx, (a, b) in enumerate(uniq):
        par = phase_parity(a, b)
        if par is not None and (a, b) not in Sset:
            passers.append((a, b, par))
    print('passers %d (%.0fs)' % (len(passers), time.time() - t0), flush=True)
    # summarize support structure of passers
    from collections import Counter
    supp = Counter()
    for (a, b, par) in passers:
        s = (a | b).bit_count()
        supp[s] += 1
    print('passer support sizes', dict(supp), flush=True)
    if passers:
        a, b, par = passers[0]
        phi = (1 - par) * np.pi / 2.0
        w1 = torch.tensor(U.word_psi(psiG, 0, 0))
        w2 = torch.tensor(U.word_psi(psiG, rev16(a), rev16(b)))
        psi = w1 + np.exp(1j * phi) * w2
        dd = U.devs_from_psi(psi).detach().numpy()
        print('SELFTEST word a=%d b=%d par=%d: good %d/35 loss %.4f/256' % (
            a, b, par, int((dd < 1e-9).sum()), float(dd.sum()) * 256), flush=True)
    # evaluate failing cut for passers, sorted by support size
    passers.sort(key=lambda w: ((w[0] | w[1]).bit_count(), w[0], w[1]))
    results = []
    for (a, b, par) in passers[:400]:
        dev, rank, t = fail_rank(a, b, par)
        results.append((dev, rank, t, a, b, par))
    results.sort()
    for r in results[:15]:
        print('dev %.4f/256 rank %d t %.3f a=%d b=%d par %d' % (
            r[0] * 256, r[1], r[2], r[3], r[4], r[5]), flush=True)
    good = [r for r in results if r[0] * 256 < 14.9]
    print('passers with failing dev < 14.9/256: %d' % len(good), flush=True)
    if results:
        np.savez('D:/lefttosolve/oma-research/union_screen_pass.npz',
                 results=np.array([(r[0], r[1], r[2], r[3], r[4], r[5])
                                   for r in results], dtype=float))
    print('DONE %.0fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
