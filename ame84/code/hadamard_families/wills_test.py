"""
Build Hadamard matrices of order 256 from explicit order-64 Williamson sequences
(downloaded data: cs.uwaterloo.ca/~cbright/willsat/williamson-64.txt, archived at
Zenodo DOI 10.5281/zenodo.1172259; Bright-Kotsireas-Ganesh SAT enumeration).

Each line contains four +-1 sequences A,B,C,D of length 64 satisfying the
Williamson property sum_X PAF_X(s) = 0 for s = 1..63.  With the corresponding
symmetric circulant matrices, the Williamson array
    [ A  B  C  D ]
    [-B  A -D  C ]
    [-C  D  A -B ]
    [-D -C  B  A ]
is a Hadamard matrix of order 256.

The data file is treated purely as numeric data.  Run with -I and explicit
sys.path entries (isolated mode does not see site-packages or the script dir).
"""
import sys

sys.path.insert(0, r'D:\lefttosolve\agents\hadamard_families')
sys.path.append(r'C:\Users\ysnly\AppData\Local\Packages\PythonSoftwareFoundation.Python.3.13_qbz5n2kfra8p0\LocalCache\local-packages\Python313\site-packages')

import os
import numpy as np
import core


def parse_line(line, n=64):
    toks = line.split()
    if len(toks) != 4 or any(len(t) != n for t in toks):
        return None
    out = []
    for t in toks:
        if set(t) - set('+-'):
            return None
        out.append(np.array([1 if ch == '+' else -1 for ch in t], dtype=np.int64))
    return out


def circulant(a):
    n = len(a)
    idx = (np.arange(n)[None, :] - np.arange(n)[:, None]) % n
    return a[idx]


def williamson_hadamard(seqs):
    A, B, C, D = [circulant(s) for s in seqs]
    return np.block([[A, B, C, D],
                     [-B, A, -D, C],
                     [-C, D, A, -B],
                     [-D, -C, B, A]])


def verify_williamson(seqs):
    n = len(seqs[0])
    sym = all(np.array_equal(s, s[(-np.arange(n)) % n]) for s in seqs)
    def paf(s):
        return np.array([int(np.dot(s, np.roll(s, k))) for k in range(n)])
    tot = sum(paf(s) for s in seqs)
    return sym, bool(np.all(tot[1:] == 0)), int(tot[0])


def main(path, max_lines=None, stride=1):
    lines = open(path, 'r').read().splitlines()
    if stride > 1:
        lines = lines[::stride]
    if max_lines:
        lines = lines[:max_lines]
    results = []
    n_ok = 0
    for ln, line in enumerate(lines):
        seqs = parse_line(line)
        if seqs is None:
            continue
        sym, will, paf0 = verify_williamson(seqs)
        if not (sym and will and paf0 == 4 * 64):
            print('data problem at line', ln, sym, will, paf0)
            continue
        H = williamson_hadamard(seqs)
        if not np.array_equal(H @ H.T, 256 * np.eye(256, dtype=np.int64)):
            print('NOT HADAMARD at line', ln)
            continue
        n_ok += 1
        losses = core.losses_from_H(H)
        vals = np.array([losses[S] for S in core.CUT_REPS])
        good = int(np.sum(vals < core.GOOD_TOL))
        total = float(vals.sum())
        results.append(dict(line=ln, good=good, total=total,
                            good_cuts=[list(S) for S in core.CUT_REPS
                                       if losses[S] < core.GOOD_TOL]))
        if good > 8:
            print('*** GOOD > 8:', ln, good, total)
            np.save(f'williamson64_line{ln}_H.npy', H)
        if (ln + 1) % 25 == 0:
            print(f'processed {ln+1} lines, valid {n_ok}, '
                  f'good range [{min(r["good"] for r in results)},'
                  f'{max(r["good"] for r in results)}], '
                  f'min total {min(r["total"] for r in results):.6f}')
    print('valid matrices tested:', n_ok)
    from collections import Counter
    print('good-count distribution:', Counter(r['good'] for r in results))
    print('max good:', max(r['good'] for r in results))
    print('min total:', min(r['total'] for r in results),
          '=', min(r['total'] for r in results) * 256, '/256')
    print('distinct good-cut sets:', len(set(tuple(map(tuple, r['good_cuts']))
                                             for r in results)))
    return results


if __name__ == '__main__':
    path = sys.argv[1] if len(sys.argv) > 1 else 'downloads_jsc/williamson-64.txt'
    ml = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    st = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    main(path, ml, st)
