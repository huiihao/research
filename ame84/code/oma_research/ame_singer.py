# -*- coding: utf-8 -*-
"""Test the 4-unitarity of the Singer difference-set Hadamard of order 256.

The (255,127,63) Singer difference set in Z_255 is D = {i : Tr(alpha^i)=0}
with alpha a primitive element of GF(2^8) and Tr the absolute trace.  The
associated Hadamard matrix of order 256 is
    H = [[1, 1^T], [1, J - 2 A]],   A_{ij} = 1[(j-i) mod 255 in D],
which satisfies H H^T = 256 I.  The flat state T = H/256 is AME(8,4) iff T is
4-unitary.  We compute the 35-cut loss; the result is 1/35 good cuts with total
loss 165.2/256, so this family is excluded.
"""
import numpy as np
from itertools import combinations


def gf_mul(a, b, poly=0x11D):
    r = 0
    while b:
        if b & 1:
            r ^= a
        b >>= 1
        a <<= 1
        if a & 0x100:
            a ^= poly
    return r


def gf_pow(a, n):
    r = 1
    while n:
        if n & 1:
            r = gf_mul(r, a)
        a = gf_mul(a, a)
        n >>= 1
    return r


def gf_trace(a):
    r, x = 0, a
    for _ in range(8):
        r ^= x
        x = gf_mul(x, x)
    return r


def singer_hadamard():
    alpha = 2
    D = set()
    for i in range(255):
        if gf_trace(gf_pow(alpha, i)) == 0:
            D.add(i)
    assert len(D) == 127
    n = 256
    H = np.ones((n, n), dtype=float)
    for i in range(255):
        for j in range(255):
            H[i, j] = 1.0 if ((j - i) % 255 in D) else -1.0
    return H


def cuts35():
    subs = []
    for S in combinations(range(8), 4):
        if tuple(sorted(set(range(8)) - set(S))) not in subs:
            subs.append(S)
    return subs


def loss35(T):
    I = np.eye(256) / 256
    devs = []
    for S in cuts35():
        cc = [k for k in range(8) if k not in S]
        M = T.transpose(list(S) + cc).reshape(256, 256)
        rho = M @ M.conj().T
        devs.append(float(np.linalg.norm(rho - I) ** 2))
    return np.array(devs)


def main():
    H = singer_hadamard()
    err = np.abs(H @ H.T - 256 * np.eye(256)).max()
    print("Hadamard check max|HH^T-256I| =", err)
    T = H.reshape((4,) * 8) / 256.0
    devs = loss35(T)
    print("good cuts:", int((devs < 1e-9).sum()), "/ 35")
    print("total loss:", devs.sum(), "=", devs.sum() * 256, "/256")
    print("max dev:", devs.max())


if __name__ == "__main__":
    main()
