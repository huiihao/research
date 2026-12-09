import numpy as np, sys
from itertools import combinations
sys.path.insert(0,'D:/lefttosolve/agents/tensor_code')

def gadd(a,b): return a^b
mul=[[0]*4 for _ in range(4)]; log={1:0,2:1,3:2}; pw={0:1,1:2,2:3}
for a in range(4):
    for b in range(4):
        mul[a][b]=0 if (a==0 or b==0) else pw[(log[a]+log[b])%3]
psiM=np.zeros((4,)*4,dtype=complex)
for x in range(4):
    for y in range(4):
        psiM[x,y,gadd(x,y),gadd(x,mul[2][y])]=0.25
O=np.load('O16_matrix.npy'); psiO=(O/4.0).reshape((4,)*4).astype(complex)
BELL=np.zeros((4,4),dtype=complex)
for i in range(4): BELL[i,i]=0.5

subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
I=np.eye(256)/256
def loss_devs(T):
    s=T.reshape((4,)*8); tot=0.0; devs=[]
    for S in subs:
        cc=[k for k in range(8) if k not in S]
        M=np.transpose(s,list(S)+cc).reshape(256,256); rho=M@M.conj().T
        d=float(np.linalg.norm(rho-I)**2); tot+=d; devs.append(d)
    return tot,devs

def lu_legs(t,rng):
    T=np.array(t).reshape((4,)*4)
    for leg in range(4):
        Z=rng.normal(size=(4,4))+1j*rng.normal(size=(4,4)); Q,R=np.linalg.qr(Z)
        T=np.moveaxis(np.tensordot(Q,T,axes=([1],[leg])),0,leg)
    return T.reshape(-1)

def build_state(t1,t2,t3):
    # T1 legs: L1,L2,L3,b1 ; T2 legs: P1,P2,b1,b2 ; T3 legs: P3,P4,P5,b2
    # labels: T1: a,b,c,d ; T2: e,f,d,g ; T3: h,i,j,g ; Bells: (k1,a),(k2,b),(k3,c)
    # boundary: P1=e,P2=f,P3=h,P4=i,P5=j ; ancilla: k1,k2,k3
    T=np.einsum('abcd,efdg,hijg,ka,lb,mc->efhijklm',
                t1.reshape((4,)*4),t2.reshape((4,)*4),t3.reshape((4,)*4),
                BELL,BELL,BELL,optimize='greedy')
    # outputs order e,f,h,i,j,k,l,m = P1,P2,P3,P4,P5,A1,A2,A3
    return T.reshape(-1)

if __name__=='__main__':
    rng=np.random.default_rng(0)
    best=(9e9,None); results=[]
    pool=[psiM.reshape(-1),psiO.reshape(-1)]
    for trial in range(60):
        ts=[lu_legs(pool[rng.integers(2)],rng) for _ in range(3)]
        T=build_state(*ts); n=np.linalg.norm(T)
        if n<1e-12: continue
        T=T/n
        l,d=loss_devs(T); good=sum(1 for x in d if x<1e-9)
        results.append((l,good,trial))
        if l<best[0]: best=(l,trial,d)
    results.sort()
    print('topologies: chain T1(3L+1b)-T2(2P+2b)-T3(3P+1b), 3 Bell anzillas')
    print('best 3 of 60 random MDS/O16 + random leg-LU configs:')
    for l,g,tr in results[:3]: print('  trial %d loss %.5f (x256 %.2f) good %d'%(tr,l,l*256,g))
    # analyze the 5-physical marginal for the best
    tr=best[1]; rng2=np.random.default_rng(tr)
    ts=[lu_legs(pool[rng2.integers(2)],rng2) for _ in range(3)]
    T=build_state(*ts); T=T/np.linalg.norm(T)
    S5=list(range(5)); cc=[5,6,7]
    M=np.transpose(T.reshape((4,)*8),S5+cc).reshape(1024,64)
    rho=M@M.conj().T; ev=np.sort(np.linalg.eigvalsh(rho))[::-1]
    print('5-physical marginal: rank@1e-9 %d, top ev %.5f, sum top64 %.5f'%(int((ev>1e-9).sum()),ev[0],ev[:64].sum()))
    for i in range(5):
        S4=[p for p in S5 if p!=i]; cc4=[k for k in range(8) if k not in S4]
        M4=np.transpose(T.reshape((4,)*8),S4+cc4).reshape(256,256); r4=M4@M4.conj().T
        print('  inside-S cut S=phys minus %d: dev x256 %.3f rank %d'%(i,float(np.linalg.norm(r4-I)**2)*256,int((np.linalg.eigvalsh(r4)>1e-9).sum())))
