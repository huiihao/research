"""Search for a self-dual [8,4,5]_16 MDS code over GF(16).

Generator form G = [I | A]; Euclidean self-duality is A A^T = I (char 2).
Random orthogonal A are produced from products of orthogonal transvections.
We reject a code as soon as a nonzero codeword of weight < 5 is found.
"""
import random

PRIM = 0b10011
exp = [0] * 32
log = [0] * 16
x = 1
for i in range(15):
    exp[i] = x
    log[x] = i
    x <<= 1
    if x & 0b10000:
        x ^= PRIM
for i in range(15, 32):
    exp[i] = exp[i - 15]

def gmul(a, b):
    if a == 0 or b == 0:
        return 0
    return exp[(log[a] + log[b]) % 15]

def dot(u, v):
    s = 0
    for a, b in zip(u, v):
        s ^= gmul(a, b)
    return s

def matmul(A, B):
    n, m, k = len(A), len(B[0]), len(B)
    C = [[0] * m for _ in range(n)]
    for i in range(n):
        for j in range(m):
            s = 0
            for t in range(k):
                s ^= gmul(A[i][t], B[t][j])
            C[i][j] = s
    return C

def transpose(A):
    return [list(r) for r in zip(*A)]

def rand_isotropic_vec(rng, n=4):
    # char 2: isotropic means u.u = sum u_i^2 = 0 (field addition), u != 0
    while True:
        v = [rng.randrange(16) for _ in range(n)]
        if v != [0] * n and dot(v, v) == 0:
            return v

def transvection(u):
    # tau_u(v) = v + (u.v) u ; orthogonal when u.u = 0 in char 2
    n = len(u)
    return [[(1 if i == j else 0) ^ gmul(u[i], u[j]) for j in range(n)] for i in range(n)]

def random_orthogonal(rng, steps=10):
    n = 4
    A = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    for _ in range(steps):
        u = rand_isotropic_vec(rng, n)
        A = matmul(transvection(u), A)
    return A

def is_selfdual_orth(A):
    I = [[1 if i == j else 0 for j in range(4)] for i in range(4)]
    return matmul(A, transpose(A)) == I

def has_low_weight_codeword(A):
    """Return True if some nonzero c gives wt(c)+wt(cA) < 5."""
    for c0 in range(16):
        for c1 in range(16):
            for c2 in range(16):
                for c3 in range(16):
                    c = [c0, c1, c2, c3]
                    if c == [0, 0, 0, 0]:
                        continue
                    w = sum(1 for v in c if v)
                    if w >= 5:
                        continue
                    for j in range(4):
                        v = gmul(c[0], A[0][j]) ^ gmul(c[1], A[1][j]) ^ gmul(c[2], A[2][j]) ^ gmul(c[3], A[3][j])
                        if v:
                            w += 1
                            if w >= 5:
                                break
                    if w < 5:
                        return True, c
    return False, None

if __name__ == '__main__':
    rng = random.Random(12345)
    for trial in range(5000):
        A = random_orthogonal(rng)
        if not is_selfdual_orth(A):
            continue
        low, c = has_low_weight_codeword(A)
        if not low:
            print("FOUND self-dual [8,4,5]_16 code at trial", trial)
            print("A =", A)
            break
    else:
        print("not found in 5000 trials")
