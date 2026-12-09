import numpy as np
from itertools import combinations
# |A> = (1/4) sum_{x,y in GF(4)} |x,y,x+y,x+omega y>  on parties 0..3
def gadd(a,b): return a^b
mul=[[0]*4 for _ in range(4)]; log={1:0,2:1,3:2}; pw={0:1,1:2,2:3}
for a in range(4):
    for b in range(4):
        mul[a][b]=0 if (a==0 or b==0) else pw[(log[a]+log[b])%3]
A=np.zeros((4,)*4,dtype=complex)
for x in range(4):
    for y in range(4):
        A[x,y,gadd(x,y),gadd(x,mul[2][y])]=0.25
# product on blocks 0123 | 4567 ; BLOCK(S)=# of S in block 1
psi=np.kron(A.reshape(-1),A.reshape(-1)).reshape((4,)*8)
I=np.eye(256)/256
from collections import defaultdict
stats=defaultdict(lambda: [0,0.0])   # s -> [count of 4-subsets, sum of deviations]
for S in combinations(range(8),4):
    s=sum(1 for p in S if p<4)
    cc=[k for k in range(8) if k not in S]
    M=np.transpose(psi,list(S)+cc).reshape(256,256); rho=M@M.conj().T
    d=float(np.linalg.norm(rho-I)**2)
    stats[s][0]+=1; stats[s][1]+=d
print('s = #parties of S in block {0,1,2,3};  4-subset count; deviation per subset (x256)')
for s in sorted(stats):
    n,tot=stats[s]
    print(' s=%d  subsets=%2d  dev/subset=%s'%(s,n,('%.6f'%(tot/n*256)) if n else '-'))
tot=sum(v[1] for v in stats.values())
print('total over all 70 subsets: %.10f  (x256 %.6f)  [= 2 x independent-cut total]'%(tot,tot*256))
print('independent-cut total = %.10f (x256 %.6f)'%(tot/2,tot*256/2))
good=sum(stats[s][0] for s in stats if abs(stats[s][1])<1e-12)
print('good 4-subsets: %d of 70  (= %d complement-paired cuts)'%(good,good//2))
print('failing subsets: %d (2 at 255/256, 32 at 15/256)'%(70-good))
