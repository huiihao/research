import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from itertools import combinations
plt.rcParams.update({'font.size':11,'axes.grid':True,'grid.alpha':0.3})
def gadd(a,b): return a^b
mul=[[0]*4 for _ in range(4)]
log={1:0,2:1,3:2}; pw={0:1,1:2,2:3}
for a in range(4):
    for b in range(4):
        mul[a][b]=0 if (a==0 or b==0) else pw[(log[a]+log[b])%3]
psi=np.zeros((4,)*4,dtype=complex)
for x in range(4):
    for y in range(4):
        psi[x,y,gadd(x,y),gadd(x,mul[2][y])]=0.25
psi8=np.kron(psi.reshape(-1),psi.reshape(-1)).reshape((4,)*8)
U=np.load('D:/lefttosolve/oma-research/ame8_Us_best2.npy')
def apply_pairs(state,Us,perm,inv):
    T=state.reshape((4,)*8); Tp=T.transpose(perm).reshape(16,16,16,16)
    for ax in range(4):
        Tp=np.moveaxis(Tp,ax,0); M=Us[ax]@Tp.reshape(16,-1); Tp=M.reshape((16,)*4); Tp=np.moveaxis(Tp,0,ax)
    return Tp.reshape((4,)*8).transpose(inv).reshape(-1)
s=apply_pairs(psi8,U,(0,4,1,5,2,6,3,7),(0,2,4,6,1,3,5,7))
S=(0,2,3,5); comp=[i for i in range(8) if i not in S]
T2=s.reshape((4,)*8).transpose(list(S)+comp).reshape(256,-1)
sv=np.linalg.svd(T2,compute_uv=False)
rho=T2@T2.conj().T; ev=np.linalg.eigvalsh(rho)
fig,axs=plt.subplots(1,2,figsize=(9,3.6))
axs[0].semilogy(np.arange(1,257),np.sort(sv),'o',ms=2,color='C0')
axs[0].axhline(1e-6,color='C3',ls='--',lw=1,label=r'threshold $10^{-6}$')
axs[0].set_xlabel('index'); axs[0].set_ylabel('singular value')
axs[0].set_title(r'(a) flattening singular values, cut $S$')
axs[0].legend(fontsize=8)
axs[1].semilogy(np.arange(1,257),np.sort(np.maximum(ev,1e-18)),'o',ms=2,color='C0')
axs[1].axhline(1/256,color='C2',ls='-',lw=1,label=r'$1/256$')
axs[1].set_xlabel('index'); axs[1].set_ylabel('eigenvalue')
axs[1].set_title(r'(b) eigenvalues of $\rho_S$')
axs[1].legend(fontsize=8)
fig.tight_layout()
fig.savefig('D:/lefttosolve/paper/figures/fig_spectrum.pdf')
fig.savefig('D:/lefttosolve/paper/figures/fig_spectrum.png',dpi=160)
plt.close(fig)
subs=[]
for S2 in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S2))) not in subs: subs.append(S2)
devs=[]
for S2 in subs:
    c2=[i for i in range(8) if i not in S2]
    T3=s.reshape((4,)*8).transpose(list(S2)+c2).reshape(256,-1)
    r=T3@T3.conj().T
    devs.append(float(np.linalg.norm(r-np.eye(256)/256)**2))
devs=np.array(devs)
fig,ax=plt.subplots(figsize=(9,3.4))
floor=1e-12
ax.semilogy(np.arange(len(devs)),np.maximum(devs,floor),'o',ms=3,color='C0')
ax.axhline(3/256,color='C3',ls='--',lw=1,label=r'$3/256$')
ax.set_xlabel('representative 4-subset index'); ax.set_ylabel(r'$\|\rho_S-I/256\|_F^2$')
ax.set_title('Deviation from maximal mixing, 35 independent four-party cuts')
ax.legend(fontsize=8)
fig.tight_layout()
fig.savefig('D:/lefttosolve/paper/figures/fig_deviations.pdf')
fig.savefig('D:/lefttosolve/paper/figures/fig_deviations.png',dpi=160)
plt.close(fig)
print('figures done; nonzero deviations:',devs[devs>1e-12],'count',int((devs>1e-12).sum()))
