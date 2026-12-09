import numpy as np, sys, itertools
sys.path.insert(0,'D:/lefttosolve/agents/tensor_code')
import cube_moduli as CM
psiM=CM.AM.ame44_mds().reshape((4,)*4)
O=np.load('D:/lefttosolve/agents/tensor_code/O16_matrix.npy'); psiO=(O/4.0).reshape((4,)*4).astype(complex)
def report(name,tensors):
    ok=True
    for tv in tensors:
        T=tv.reshape((4,)*4)
        for p in [(0,1),(0,2),(0,3)]:
            cc=[k for k in range(4) if k not in p]
            M=np.transpose(T,list(p)+cc).reshape(16,16)
            ok = ok and np.allclose(M@M.conj().T,np.eye(16)/16,atol=1e-10)
    st=CM.build_cube(tensors); l,d=CM.ame_loss(st)
    print('%-28s all tensors AME(4,4)=%s  loss=%.6f (x256 %.3f)  exact-good cuts=%d'%(name,ok,l,l*256,sum(1 for x in d if x<1e-9)))
    return l,d
rng=np.random.default_rng(3)
def haar(n):
    Z=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n)); Q,R=np.linalg.qr(Z); return Q
def lu_tensor(t):
    T=t.copy()
    for leg in range(4):
        U=haar(4)
        T=np.moveaxis(np.tensordot(U,T,axes=([1],[leg])),0,leg)
    return T.reshape(-1)
report('MDS x8, identity bonds',[psiM.reshape(-1) for _ in range(8)])
for trial in range(3):
    report('MDS x8, random leg LU #%d'%trial,[lu_tensor(psiM) for _ in range(8)])
report('O16 x8, identity bonds',[psiO.reshape(-1) for _ in range(8)])
