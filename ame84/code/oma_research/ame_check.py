import numpy as np

# GF(4): elements 0,1,2(w),3(w^2); add = xor; mul via log table (w=2 primitive)
def gadd(a,b): return a ^ b
mul = [[0]*4 for _ in range(4)]
log = {1:0, 2:1, 3:2}
pw  = {0:1, 1:2, 2:3}
for a in range(4):
    for b in range(4):
        if a==0 or b==0: mul[a][b]=0
        else: mul[a][b]=pw[(log[a]+log[b])%3]
print('mul table', mul)

def ame44_state():
    psi = np.zeros((4,)*4, dtype=complex)
    for x in range(4):
        for y in range(4):
            psi[x, y, gadd(x,y), gadd(x, mul[2][y])] += 0.25
    return psi

def reduced_mixed(psi, n, d, S):
    # psi: vector length d^n; return reduced density matrix on subset S (rho = A A^dag)
    T = psi.reshape((d,)*n)
    comp = [i for i in range(n) if i not in S]
    T2 = np.transpose(T, S + comp)
    A = T2.reshape(d**len(S), -1)
    return A @ A.conj().T

psi = ame44_state()
for S in [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]:
    rho = reduced_mixed(psi,4,4,list(S))
    dev = np.linalg.norm(rho - np.eye(16)/16)
    print('subset',S,'deviation',dev)
print('norm', np.linalg.norm(psi))
