import numpy as np, sys
from itertools import combinations
M=np.load(sys.argv[1])  # 1024 x 64
print('M shape',M.shape,'norm',np.linalg.norm(M),'MMdag - P?')
P=np.load('stab_V_projector.npy')
print('max |MM^dag - P_V| =',np.abs(M@M.conj().T-P).max())
psi=M.reshape((4,)*8)/8.0
I=np.eye(256)/256
subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
devs=[]
for S in subs:
    cc=[k for k in range(8) if k not in S]
    A=np.transpose(psi,list(S)+cc).reshape(256,256); rho=A@A.conj().T
    d=float(np.linalg.norm(rho-I)**2)
    t=sum(1 for p in S if p>=5)  # ancilla parties T={5,6,7}
    devs.append((d,S,t))
devs.sort(reverse=True)
tot=sum(d for d,_,_ in devs)
print('total 35-cut loss = %.9f (x256 %.6f)'%(tot,tot*256))
print('exact-zero cuts (<1e-12):',sum(1 for d,_,_ in devs if d<1e-12))
for t in range(4):
    ds=[d for d,_,tt in devs if tt==t]
    print('  t=%d cuts: n=%d sum x256 %.4f  max x256 %.3e  exact-zero %d'%(t,len(ds),sum(ds)*256,max(ds)*256 if ds else 0,sum(1 for d in ds if d<1e-12)))
print('worst 6 cuts:')
for d,S,t in devs[:6]: print('   ',S,'t=%d dev x256 %.6f'%(t,d*256))
print('smallest mixed (t=1,2) deviations:')
mix=sorted([(d,S,t) for d,S,t in devs if t in (1,2)])
for d,S,t in mix[-6:]: print('   ',S,'t=%d dev x256 %.3e'%(t,d*256))
