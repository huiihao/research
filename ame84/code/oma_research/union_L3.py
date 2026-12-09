# -*- coding: utf-8 -*-
"""L=3 union-stabilizer test on the GF(4) graph-state base.

On each flat cut A, M_A = sum_l alpha_l u_l^(A) must be unitary, where
u_l^(A) = W_l s_l is a Pauli supported on A.  For the triple (I, W2, W3) the
conditions on x_ll' = alpha_l conj(alpha_l') are:
    Re(x)=0 if Q = u_l u_l'^dag is Hermitian, Im(x)=0 if anti-Hermitian.
With alpha_1=1 this fixes the phase class of alpha_2, alpha_3; magnitudes are
free.  Consistency across all 34 flat cuts requires the Hermiticity parity
sigma_ll'(A) to be cut independent for each pair and
sigma_12 + sigma_13 + sigma_23 = 1 (mod 2).
Passing triples are scanned over the two magnitudes; the failing cut can have
rank up to 9*16 = 144 (dev as low as 1/256 for rank 128).
"""
import numpy as np
import torch
import time

torch.set_default_dtype(torch.float64)
try:
    torch.set_num_threads(2)
except Exception:
    pass
import union_screen as SS
import union_stab as U

psiG = SS.psiG
G = SS.G
U0 = SS.fail[0]
comp0 = [k for k in range(8) if k not in U0]


def dagger(P):
    return (P[0], P[1], (-P[2]) % 4)


def u_of(a, b, Bq, Minv):
    delta = SS.restrict(a, b, Bq)
    v = np.array([(delta >> k) & 1 for k in range(16)], dtype=np.uint8)
    c = (Minv @ v) % 2
    s = (0, 0, 0)
    for i in range(16):
        if c[i]:
            s = SS.mul(s, SS.gen[i])
    return SS.mul((a, b, 0), s)


def pair_sigma(w1, w2):
    vals = set()
    for (Bq, Minv) in SS.cutdata:
        u1 = u_of(w1[0], w1[1], Bq, Minv)
        u2 = u_of(w2[0], w2[1], Bq, Minv)
        Q = SS.mul(u1, dagger(u2))
        vals.add((Q[2] + ((Q[0] & Q[1]).bit_count() % 2)) & 1)
        if len(vals) > 1:
            return None
    return vals.pop()


def word_list():
    rng = np.random.default_rng(9)
    cands = []
    for q in range(16):
        cands += [(1 << q, 0), (0, 1 << q), (1 << q, 1 << q)]
    for q1 in range(16):
        for q2 in range(q1 + 1, 16):
            for aa in range(4):
                for bb in range(4):
                    if aa == 0 and bb == 0:
                        continue
                    a = ((aa & 1) << q1) | (((aa >> 1) & 1) << q2)
                    b = ((bb & 1) << q1) | (((bb >> 1) & 1) << q2)
                    cands.append((a, b))
    for _ in range(600):
        k = int(rng.integers(3, 7))
        qs = rng.choice(16, size=k, replace=False)
        a = b = 0
        for q in qs:
            if rng.integers(2):
                a |= 1 << int(q)
            if rng.integers(2):
                b |= 1 << int(q)
        if (a, b) != (0, 0):
            cands.append((a, b))
    seen = set()
    out = []
    for w in cands:
        if w in seen or w == (0, 0):
            continue
        seen.add(w)
        out.append(w)
    return out


def branch_mat(w):
    psi = torch.tensor(U.word_psi(psiG, SS.rev16(w[0]), SS.rev16(w[1])))
    psi = psi / psi.norm()
    T = psi.reshape((4,) * 8)
    return T.permute(*U0, *comp0).reshape(256, 256)


def fail_dev(Ms, alphas):
    M = sum(al * Ms[l] for l, al in enumerate(alphas))
    N = float(sum(abs(al) ** 2 for al in alphas))
    rho = M @ M.conj().T / N
    dev = float(((rho - U.I256).conj() * (rho - U.I256)).sum().real)
    return dev


def rank_of(Ms, alphas):
    M = sum(al * Ms[l] for l, al in enumerate(alphas))
    sv = torch.linalg.svdvals(M)
    return int((sv > 1e-6).sum())


def main():
    t0 = time.time()
    words = word_list()
    # L=2 passers (sigma of pair (I,W) cut-independent); exclude W in S
    passers = [w for w in words
               if w not in SS.Sset and pair_sigma((0, 0), w) is not None]
    print('L=2 passers:', len(passers), flush=True)
    rng = np.random.default_rng(321)
    # candidate triples: W2,W3 both L=2 passers, pair (W2,W3) also passes,
    # consistency sigma12^sigma13^sigma23 = 1, branches distinct (diff not in S)
    triples = []
    idx = list(range(len(passers)))
    trials = 0
    while len(triples) < 400 and trials < 20000:
        trials += 1
        i, j = rng.choice(idx, size=2, replace=False)
        w2, w3 = passers[i], passers[j]
        if (w2[0] ^ w3[0], w2[1] ^ w3[1]) in SS.Sset:
            continue
        s12 = pair_sigma((0, 0), w2)
        s13 = pair_sigma((0, 0), w3)
        s23 = pair_sigma(w2, w3)
        if s23 is None:
            continue
        if (s12 ^ s13 ^ s23) == 1:
            triples.append((w2, w3, s12, s13, s23))
    print('consistent triples found: %d (trials %d, %.0fs)' % (
        len(triples), trials, time.time() - t0), flush=True)
    if not triples:
        return
    # magnitude grid (signed): r=0 is the L=2 boundary, excluded
    grid = [-4.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 4.0]
    best = (1e9, None, None, None)
    nscan = 0
    for (w2, w3, s12, s13, s23) in triples:
        # branch states and failing-cut matrices
        Ms = [branch_mat((0, 0)), branch_mat(w2), branch_mat(w3)]
        ph2 = 1j ** (1 - s12)
        ph3 = 1j ** (1 - s13)
        lb = 1e9
        arg = None
        for r2 in grid:
            for r3 in grid:
                al = [1.0, r2 * ph2, r3 * ph3]
                d = fail_dev(Ms, al)
                if d < lb:
                    lb = d
                    arg = (r2, r3)
        nscan += 1
        if lb < best[0]:
            best = (lb, (w2, w3, s12, s13, s23), arg, Ms)
            print('NEW BEST dev %.4f/256 rank %d triple %s %s sigmas %d%d%d '
                  'r %s t %.0f' % (lb * 256, rank_of(Ms, [1, arg[0] * ph2,
                                                         arg[1] * ph3]),
                                   w2, w3, s12, s13, s23, arg,
                                   time.time() - t0), flush=True)
        if nscan % 50 == 0:
            print(' scanned %d triples best %.4f/256 t %.0f' % (
                nscan, best[0] * 256, time.time() - t0), flush=True)
        if time.time() - t0 > 240:
            print('time budget reached at %d triples' % nscan, flush=True)
            break
    print('DONE scanned %d best dev %.6f/256 at %s r %s' % (
        nscan, best[0] * 256, best[1], best[2]), flush=True)
    if best[1] is not None:
        w2, w3, s12, s13, s23 = best[1]
        r2, r3 = best[2]
        al = [1.0, r2 * 1j ** (1 - s12), r3 * 1j ** (1 - s13)]
        # full 35-cut verification of the best triple
        psi = sum(al[l] * torch.tensor(
            U.word_psi(psiG, SS.rev16(w[0]), SS.rev16(w[1])))
            for l, w in enumerate([(0, 0), w2, w3]))
        dd = U.devs_from_psi(psi).detach().numpy()
        print('VERIFY best: good %d/35 loss %.4f/256 max %.4f/256' % (
            int((dd < 1e-9).sum()), float(dd.sum()) * 256,
            float(dd.max()) * 256), flush=True)
        np.save('D:/lefttosolve/oma-research/union_L3_best_state.npy',
                (psi / psi.norm()).detach().numpy())
        np.savez('D:/lefttosolve/oma-research/union_L3_best_config.npz',
                 w2=np.array(w2), w3=np.array(w3), alpha=np.array(al),
                 devs=dd)


if __name__ == '__main__':
    main()
