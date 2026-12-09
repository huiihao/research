"""
Random sampling of the Bush-type Latin-square construction at order 256.

Free parameters:
  * H_16: any Hadamard matrix of order 16 (column 0 = all ones),
  * L: any Latin square of order 16 with constant diagonal 0,
  * column permutations of H_16 (columns 1..15; rows are irrelevant because a
    row permutation induces a simultaneous permutation of the 256 indices and
    therefore preserves all 4-cut losses).
Random Latin squares are produced from a group table by random intercalate
switches that avoid the diagonal cells, so the constant diagonal is preserved.
"""
import itertools
import random
import numpy as np
import core
from bush_latin import (h16_sylvester, h16_singer_design, h16_mcfarland_menon,
                        normalize_col0, build_bush_latin, check_bush_latin,
                        group_latins, h16_complex_variants)
from bush_groups import make_abelian


def random_column_permutation(H, rng, keep_first=True):
    n = H.shape[1]
    if keep_first:
        p = [0] + rng.sample(list(range(1, n)), n - 1)
    else:
        p = rng.sample(list(range(n)), n)
    Hp = H[:, p]
    # column 0 of Hp must be all ones; if not, relabel symbols is equivalent
    # to choosing which position holds the all-ones column: we require it at 0.
    return Hp


def latin_intercalate_randomize(L, rng, n_swaps=200):
    n = len(L)
    L = [row[:] for row in L]
    diag = lambda r, c: r == c
    for _ in range(n_swaps):
        # pick two distinct rows and columns
        r1, r2 = rng.sample(range(n), 2)
        c1, c2 = rng.sample(range(n), 2)
        cells = [(r1, c1), (r1, c2), (r2, c1), (r2, c2)]
        if any(diag(r, c) for r, c in cells):
            continue
        a = L[r1][c1]; b = L[r1][c2]
        if a == b:
            continue
        if L[r2][c1] == b and L[r2][c2] == a:
            L[r1][c1], L[r1][c2] = b, a
            L[r2][c1], L[r2][c2] = a, b
    return L


def check_latin_diag(L):
    n = len(L)
    return (all(sorted(row) == list(range(n)) for row in L)
            and all(sorted(L[i][j] for i in range(n)) == list(range(n)) for j in range(n))
            and all(L[i][i] == 0 for i in range(n)))


def main():
    rng = random.Random(2026)
    complex_variants = h16_complex_variants()
    h16s = {
        'Sylvester': h16_sylvester(),
        'Singer': h16_singer_design(),
        'DFT16': core.dft_hadamard(16),
        'McF16_Z4': normalize_col0(h16_mcfarland_menon(
            *make_abelian([4]), (0, 1, 2))),
        'McF16_Z2^2': normalize_col0(h16_mcfarland_menon(
            *make_abelian([2, 2]), (0, 1, 2))),
        'C_F4xF4': complex_variants['F4xF4'],
    }
    base_latins = group_latins()

    # random Latin squares from the Z16 group table
    L0 = base_latins['Z16']
    latins = {'Z16': L0}
    for t in range(8):
        Lr = latin_intercalate_randomize(L0, rng, 300)
        assert check_latin_diag(Lr)
        latins[f'Z16rand{t}'] = Lr

    results = []
    t_best = -1
    t0 = __import__('time').time()
    for hname, H in h16s.items():
        cplx = bool(np.iscomplexobj(H))
        n_trials = 12
        for t in range(n_trials):
            if t == 0:
                Hp = H
            else:
                Hp = random_column_permutation(H, rng)
            assert np.allclose(Hp[:, 0], 1)
            lname = list(latins)[t % len(latins)]
            L = latins[lname]
            Hb = build_bush_latin(Hp, L)
            chk = check_bush_latin(Hb, 16, cplx)
            assert chk['hadamard'] and chk['diag'] and chk['offdiag'], (hname, t, chk)
            losses = core.losses_from_H(Hb)
            vals = np.array([losses[S] for S in core.CUT_REPS])
            good = int(np.sum(vals < core.GOOD_TOL))
            total = float(vals.sum())
            results.append(dict(H=hname, perm=t, L=lname, good=good, total=total,
                                good_cuts=[list(S) for S in core.CUT_REPS
                                           if losses[S] < core.GOOD_TOL]))
            if total < t_best or t == 0:
                pass
        print(f"[{hname}] {n_trials} column-permutation trials done, "
              f"elapsed {__import__('time').time()-t0:.1f}s")

    print("\nSummary per H16 (over random column perms and random Latin squares):")
    for hname in h16s:
        rs = [r for r in results if r['H'] == hname]
        print(f"  {hname:12s} good in [{min(r['good'] for r in rs)}, {max(r['good'] for r in rs)}], "
              f"total in [{min(r['total'] for r in rs):.6f}, {max(r['total'] for r in rs):.6f}]")
    print("Overall max good:", max(r['good'] for r in results))
    best = min(results, key=lambda r: r['total'])
    print("Overall min total:", best['total'], "with", best['H'], best['L'], "good", best['good'])

    # tensor product prediction checks: H4 (x) B64 should have gamma(B64) good cuts
    from factor_cuts import h64_dft, h64_singer, h64_sylvester, good_subsets
    H4 = core.sylvester_hadamard(4)
    for name, B in [('Sylvester64', h64_sylvester()), ('DFT64', h64_dft()),
                    ('Singer64', h64_singer())]:
        gamma = len(good_subsets(B, 3, 3))
        H = np.kron(H4, B)
        losses = core.losses_from_H(H)
        vals = np.array([losses[S] for S in core.CUT_REPS])
        good = int(np.sum(vals < core.GOOD_TOL))
        print(f"H4 (x) {name}: predicted good cuts gamma={gamma}, "
              f"actual good={good}, total={vals.sum():.6f} (= {vals.sum()*256:.3f}/256)")

    # sanity: row permutation of H16 should preserve losses
    Hp = h16s['Sylvester'][rng.sample(range(16), 16)]
    Lb = base_latins['D16']
    Hb1 = build_bush_latin(h16s['Sylvester'], Lb)
    Hb2 = build_bush_latin(Hp, Lb)
    l1 = np.array([core.losses_from_H(Hb1)[S] for S in core.CUT_REPS])
    l2 = np.array([core.losses_from_H(Hb2)[S] for S in core.CUT_REPS])
    print("row-permutation invariance check max |loss difference|:",
          float(np.max(np.abs(l1 - l2))))


if __name__ == '__main__':
    main()
