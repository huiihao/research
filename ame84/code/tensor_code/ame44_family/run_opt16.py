import torch, numpy as np, time, sys
torch.set_default_dtype(torch.float64)
try: torch.set_num_threads(4)
except Exception: pass
import opt_torch as O
from net_scan import gen_topology, contract as np_contract, ranks5, devs35
import p16_family as F
from run_opt import reproduce

P0mat=F.build_P()
nzpos=[]
for a in range(16):
    for b in range(16):
        if P0mat[a,b]!=0:
            nzpos.append(a*16+b)
P0flat=torch.tensor((P0mat/4.0).reshape(-1),dtype=torch.complex128)
IDX=torch.tensor(nzpos,dtype=torch.long)
def make_tensor16(phases):
    M=torch.ones(256,dtype=torch.complex128)
    M=M.index_put((IDX,), torch.exp(1j*phases))
    return (P0flat*M).reshape((4,4,4,4))
def tensor16_np(phases):
    P=P0mat.astype(complex).copy()
    for k,(a,b) in enumerate([(a,b) for a in range(16) for b in range(16) if P0mat[a,b]!=0]):
        P[a,b]=P[a,b]*np.exp(1j*phases[k])
    return (P/4.0).reshape((4,4,4,4))

def run(T,seed,trial,iters=350,lr=0.02,iseed=0):
    bonds,phys,log,_=reproduce(T,'O16',seed,trial)
    rng=np.random.default_rng(iseed)
    ph0=rng.uniform(0,2*np.pi,(T,16))
    # numpy bare check
    tens_np=[tensor16_np(ph0[v]) for v in range(T)]
    try:
        S=np_contract(tens_np,bonds,phys,log)
    except RuntimeError:
        print('DISCONNECTED'); return
    S=S/np.linalg.norm(S); d=devs35(S); bare=float(d.sum())
    print('enph16 scenario T=%d seed=%d trial=%d iseed=%d : bare %.4f/256'%(T,seed,trial,iseed,bare*256),flush=True)
    torch.manual_seed(iseed)
    phi=torch.tensor(ph0,dtype=torch.float64,requires_grad=True)
    Es=[torch.zeros(4,4,dtype=torch.complex128,requires_grad=True) for _ in range(len(bonds))]
    Hl=torch.zeros(64,64,dtype=torch.complex128,requires_grad=True)
    # random init for bonds/U
    g=torch.Generator().manual_seed(iseed)
    for e in Es: e.data=0.1*torch.randn(4,4,dtype=torch.complex128,generator=g)
    Hl.data=0.02*torch.randn(64,64,dtype=torch.complex128,generator=g)
    params=[phi]+Es+[Hl]
    opt=torch.optim.Adam(params,lr=lr)
    best=(1e9,None); t0=time.time()
    for it in range(iters):
        if it in (150,300): 
            for gr in opt.param_groups: gr['lr']*=0.5
        opt.zero_grad()
        tens=[make_tensor16(phi[v]) for v in range(T)]
        Us=[O.unitary_from_params(e) for e in Es]
        Ulog=O.unitary_from_params(Hl)
        S=O.build_and_loss(bonds,phys,log,tens,Us,Ulog)
        L=O.loss35(S); L.backward(); opt.step()
        v=float(L.detach())
        if v<best[0]: best=(v,S.detach().clone())
        if it%50==0: print('  it %d L %.4f/256 best %.4f/256 t %.1f'%(it,v*256,best[0]*256,time.time()-t0),flush=True)
    print('DONE best %.8f (%.4f/256)'%(best[0],best[0]*256),flush=True)
    St=best[1]; St=St/St.norm()
    np.save('D:/lefttosolve/agents/tensor_code/ame44_family/beststate16_T%d_s%d_t%d_i%d.npy'%(T,seed,trial,iseed),St.reshape(-1).detach().numpy())
if __name__=='__main__':
    T=int(sys.argv[1]); seed=int(sys.argv[2]); trial=int(sys.argv[3]); iters=int(sys.argv[4]); lr=float(sys.argv[5]); iseed=int(sys.argv[6])
    run(T,seed,trial,iters,lr,iseed)
