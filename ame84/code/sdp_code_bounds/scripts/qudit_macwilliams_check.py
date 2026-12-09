"""Numerically verify the qudit quantum MacWilliams identity used in the SDP:
B_j = D^{-n} sum_i K_j(i;n,Q) A_i,  Q=D^2,
for random pure states on (C^D)^{otimes n}, with Heisenberg-Weyl Pauli basis.
"""
import numpy as np
from itertools import product

def paulis(D):
    # generalized Pauli operators X^a Z^b, a,b in Z_D
    X = np.roll(np.eye(D), 1, axis=1)  # X|i> = |i+1>
    Z = np.diag(np.exp(2j * np.pi * np.arange(D) / D))
    out = []
    labels = []
    for a in range(D):
        for b in range(D):
            out.append(np.linalg.matrix_power(X, a) @ np.linalg.matrix_power(Z, b))
            labels.append((a, b))
    return out, labels

def tensor_paulis(D, n):
    P1, lab1 = paulis(D)
    ops = []
    labels = []
    for idx in product(range(D * D), repeat=n):
        M = np.array([[1.0 + 0j]])
        wt = 0
        for k, i in enumerate(idx):
            M = np.kron(M, P1[i])
            if lab1[i] != (0, 0):
                wt += 1
        ops.append(M)
        labels.append((idx, wt))
    return ops, labels

def kraw(j, i, n, Q):
    from math import comb
    return sum(((-1) ** al) * (Q - 1) ** (j - al) * comb(i, al) * comb(n - i, j - al)
               for al in range(j + 1))

D, n = 4, 2
ops, labels = tensor_paulis(D, n)
rng = np.random.default_rng(7)
psi = rng.normal(size=D ** n) + 1j * rng.normal(size=D ** n)
psi /= np.linalg.norm(psi)
rho = np.outer(psi, psi.conj())
A = np.zeros(n + 1)
B = np.zeros(n + 1)
for M, (idx, wt) in zip(ops, labels):
    A[wt] += abs(np.trace(M @ rho)) ** 2
    B[wt] += np.trace(M @ rho @ M.conj().T @ rho).real
print("A =", np.round(A, 6))
print("B =", np.round(B, 6))
for j in range(n + 1):
    rhs = D ** (-n) * sum(kraw(j, i, n, D * D) * A[i] for i in range(n + 1))
    print(f"j={j}: B_j={B[j]:.8f}  MacWilliams={rhs:.8f}  diff={B[j]-rhs:.2e}")
print("sum A =", A.sum(), " D^n * tr(rho^2) =", D ** n * np.trace(rho @ rho).real)
