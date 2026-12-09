"""
Labeling sweep for the cyclic Singer (255,127,63) Hadamard matrix of order 256.

Different primitive elements of GF(256) give difference sets D_k = k*D (k a unit
mod 255), and translations D+s give further developed matrices.  As matrices,
H(D') = Q H(D) Q^T for a group permutation Q, but such Q is NOT local (not a
product of per-party permutations), so the 4-cut losses can change.  We test:
  * all 128 multipliers k in (Z/255)^*,
  * all 255 translations s in Z_255,
  * a random sample of affine maps D -> kD+s.
"""
import random
import numpy as np
import core


def build_singer_H(D, v=255):
    Dset = set(D)
    N = np.zeros((v, v), dtype=np.int64)
    for g in range(v):
        for h in range(v):
            if (h - g) % v in Dset:
                N[g, h] = 1
    S = 2 * N - 1
    H = np.ones((v + 1, v + 1), dtype=np.int64)
    H[1:, 1:] = S
    return H


def units255():
    return [k for k in range(1, 255) if np.gcd(k, 255) == 1]


def main():
    D0 = core.singer_difference_set_z255()
    assert len(D0) == 127
    H0 = build_singer_H(D0)
    assert np.array_equal(H0 @ H0.T, 256 * np.eye(256, dtype=np.int64))
    base = core.summarize(H0, "Singer D natural")
    results = []

    def test(tag, D):
        H = build_singer_H(D)
        if not np.array_equal(H @ H.T, 256 * np.eye(256, dtype=np.int64)):
            raise RuntimeError("not Hadamard " + tag)
        losses = core.losses_from_H(H)
        vals = np.array([losses[S] for S in core.CUT_REPS])
        good = int(np.sum(vals < core.GOOD_TOL))
        total = float(vals.sum())
        results.append(dict(tag=tag, good=good, total=total,
                            good_cuts=[list(S) for S in core.CUT_REPS
                                       if losses[S] < core.GOOD_TOL]))
        return good, total

    print("--- multipliers k*D ---")
    for k in units255():
        test(f'mult{k}', {(k * d) % 255 for d in D0})
    mult = [r for r in results if r['tag'].startswith('mult')]
    best = max(mult, key=lambda r: r['good'])
    print("multiplier sweep: max good", best['good'], "at", best['tag'],
          "min total", min(r['total'] for r in mult))
    from collections import Counter
    print("good-count distribution over multipliers:",
          Counter(r['good'] for r in mult))

    print("--- translations D+s ---")
    for s in range(255):
        test(f'trans{s}', {(d + s) % 255 for d in D0})
    trans = [r for r in results if r['tag'].startswith('trans')]
    print("translation sweep: max good", max(r['good'] for r in trans),
          "good-count distribution:", Counter(r['good'] for r in trans))
    print("min total over translations:", min(r['total'] for r in trans))

    print("--- random affine maps kD+s ---")
    rng = random.Random(7)
    for _ in range(200):
        k = rng.choice(units255()); s = rng.randrange(255)
        test(f'aff{k}_{s}', {(k * d + s) % 255 for d in D0})
    aff = [r for r in results if r['tag'].startswith('aff')]
    print("affine sample: max good", max(r['good'] for r in aff),
          "good-count distribution:", Counter(r['good'] for r in aff))

    print("\nOVERALL max good:", max(r['good'] for r in results))
    print("OVERALL min total:", min(r['total'] for r in results))


if __name__ == '__main__':
    main()
