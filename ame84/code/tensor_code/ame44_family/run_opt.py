import torch, numpy as np, time, sys
torch.set_default_dtype(torch.float64)
try: torch.set_num_threads(4)
except Exception: pass
import opt_torch as O
from net_scan import gen_topology, contract as np_contract, ranks5, devs35, psiO, GEN
import p16_family as F

def reproduce(T,mode,seed,trial):
    rng=np.random.default_rng(seed); rng_ph=np.random.default_rng(seed+1000003)
    bonds=phys=log=None; ph=None
    for t in range(trial+1):
        bonds,phys,log=gen_topology(T,rng)
        if mode=='enph1': ph=rng_ph.uniform(0,2*np.pi,T)
        elif mode=='O16': pass
        elif mode=='enph16': ph=rng_ph.uniform(0,2*np.pi,(T,16))
    return bonds,phys,log,ph

def tensors_from(T,mode,ph):
    if mode=='O16':
        return [torch.tensor(psiO,dtype=torch.complex128) for _ in range(T)]
    if mode=='gen0':
        return [torch.tensor(GEN[0],dtype=torch.complex128) for _ in range(T)]
    if mode=='gen1':
        return [torch.tensor(GEN[1],dtype=torch.complex128) for _ in range(T)]
    if mode=='genmix':
        return [torch.tensor(GEN[int(v)%2],dtype=torch.complex128) for v in range(T)]
    if mode=='enph1':
        return [O.make_tensor(ph[v]) for v in range(T)]
    raise ValueError(mode)

def run(T,mode,seed,trial,iters=300,lr=0.02,random_init=False,iseed=None):
    bonds,phys,log,ph=reproduce(T,mode,seed,trial)
    # bare numpy check
    if mode=='O16':
        tens_np=[psiO.copy() for _ in range(T)]
    elif mode=='gen0':
        tens_np=[GEN[0].copy() for _ in range(T)]
    elif mode=='gen1':
        tens_np=[GEN[1].copy() for _ in range(T)]
    else:
        tens_np=[F.enphased({(0,0):float(ph[v])}) for v in range(T)]
    try:
        S=np_contract(tens_np,bonds,phys,log)
    except RuntimeError:
        print('DISCONNECTED'); return
    S=S/np.linalg.norm(S); d=devs35(S); bare=float(d.sum())
    print('scenario T=%d mode=%s seed=%d trial=%d : bare loss %.6f (%.3f/256) good %d max %.6f'%(T,mode,seed,trial,bare,bare*256,int((d<1e-9).sum()),float(d.max())),flush=True)
    # parameters
    params=[]
    if mode in ('enph1','enph16','enph_multi'):
        phi=torch.tensor(ph,dtype=torch.float64,requires_grad=True); params.append(phi)
    else:
        phi=None
    Es=[torch.zeros(4,4,dtype=torch.complex128,requires_grad=True) for _ in range(len(bonds))]
    Hl=torch.zeros(64,64,dtype=torch.complex128,requires_grad=True)
    if random_init:
        s0 = (seed*1000003+trial) if iseed is None else iseed
        torch.manual_seed(s0)
        rng=torch.Generator().manual_seed(s0)
        for e in Es:
            e.data=0.1*torch.randn(4,4,dtype=torch.complex128,generator=rng)
        Hl.data=0.02*torch.randn(64,64,dtype=torch.complex128,generator=rng)
    params+=Es+[Hl]
    opt=torch.optim.Adam(params,lr=lr)
    best=(1e9,None,None); t0=time.time()
    for it in range(iters):
        if it in (150,300,450): 
            for g in opt.param_groups: g['lr']*=0.5
        opt.zero_grad()
        tens=tensors_from(T,mode,phi)
        Us=[O.unitary_from_params(e) for e in Es]
        Ulog=O.unitary_from_params(Hl)
        S=O.build_and_loss(bonds,phys,log,tens,Us,Ulog)
        L=O.loss35(S)
        L.backward(); opt.step()
        v=float(L.detach())
        if v<best[0]:
            best=(v,S.detach().clone(),None)
        if it%50==0:
            Lv=float(L.detach())
            print('  it %d L %.6f (%.3f/256) best %.6f (%.3f/256) t %.1f'%(it,Lv,Lv*256,best[0],best[0]*256,time.time()-t0),flush=True)
    # final
    with torch.no_grad():
        tens=tensors_from(T,mode,phi)
        Us=[O.unitary_from_params(e) for e in Es]
        Ulog=O.unitary_from_params(Hl)
        S=O.build_and_loss(bonds,phys,log,tens,Us,Ulog)
        L=float(O.loss35(S))
    print('DONE best %.8f (%.4f/256) final %.8f'%(best[0],best[0]*256,L),flush=True)
    St=best[1]
    if St is not None:
        St=St/St.norm()
        np.save('D:/lefttosolve/agents/tensor_code/ame44_family/beststate_T%d_%s_s%d_t%d_i%s.npy'%(T,mode,seed,trial,str(iseed)),St.reshape(-1).detach().numpy())
    return best[0]

if __name__=='__main__':
    T=int(sys.argv[1]); mode=sys.argv[2]; seed=int(sys.argv[3]); trial=int(sys.argv[4]); iters=int(sys.argv[5]) if len(sys.argv)>5 else 300; lr=float(sys.argv[6]) if len(sys.argv)>6 else 0.02
    ri=(len(sys.argv)>7 and sys.argv[7]=='rand')
    iseed=int(sys.argv[8]) if len(sys.argv)>8 else None
    run(T,mode,seed,trial,iters,lr,ri,iseed)
