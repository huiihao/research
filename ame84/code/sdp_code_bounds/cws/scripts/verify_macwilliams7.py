"""Exact verification of the MacWilliams transform and the unique admissible
weight enumerator for a min-weight-4 self-dual Z4 symplectic code of length 7."""
import sympy as sp
from math import comb

x, y = sp.symbols('x y')
n, Q, D = 7, 16, 4

def poly_from_A(A):
    return sum(A[j] * x**(n-j) * y**j for j in range(n+1))

def transform(P):
    # per-party Fourier: identity weight x -> x+(Q-1)y = x+15y, nonidentity y -> x-y
    return sp.expand(P.subs({x: x + (Q-1)*y, y: x - y}, simultaneous=True) / D**n)

# 1. Check the transform on the known self-dual code L = {(a,0)}:
#    A_w = C(7,w) 3^w  ->  W = (x+3y)^7
A_L = [comb(n, j) * 3**j for j in range(n+1)]
W_L = poly_from_A(A_L)
print("L enumerator W_L =", sp.factor(W_L))
print("transform(W_L) == W_L :", sp.simplify(transform(W_L) - W_L) == 0)

# 2. Solve the self-dual system A_j = D^-n sum_i K_j(i) A_i with A0=1, A1=A2=A3=0.
def K(j, i):
    return sum(((-1)**al) * (Q-1)**(j-al) * comb(i, al) * comb(n-i, j-al)
               for al in range(j+1))
# equations for j=0..7 in unknowns A4..A7
M = sp.zeros(8, 4); rhs = sp.zeros(8, 1)
for j in range(8):
    for idx, i in enumerate(range(4, 8)):
        M[j, idx] = (D**n if j == i else 0) - K(j, i)
    rhs[j] = K(j, 0)*1 + sum(K(j, i)*0 for i in range(1, 4))
# j=0 equation: D^n A0 - sum_i K_0(i)A_i = 0 -> -sum_{i>=4} A_i = 1 - D^n
rhs[0] = 1 - D**n
print("rank M =", M.rank(), " augmented rank =", M.row_join(rhs).rank())
sol = M.gauss_jordan_solve(rhs)[0]
A = [1, 0, 0, 0] + [sp.nsimplify(s) for s in sol]
print("unique solution A =", A)
print("sum A =", sum(A))

# 3. Polynomial identity for A
W_A = poly_from_A(A)
print("transform(W_A) == W_A :", sp.simplify(transform(W_A) - W_A) == 0)
print("W_A(1,1) =", sp.expand(W_A).subs({x: 1, y: 1}))
