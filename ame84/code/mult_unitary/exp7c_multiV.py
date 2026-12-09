import numpy as np, sys, time
sys.path.insert(0, r'D:\lefttosolve\agents\mult_unitary')
from ame_lib import devs_T, CUTS
import torch
torch.set_default_dtype(torch.float64)

NQ=10; DIM=1<<NQ
J2=np.array([[0,0,1,0],[0,0,0,1],[1,0,0,0],[0,1,0,0]],dtype=np.uint8)
IDX=np.arange(DIM); PC=np.array([bin(i).count("1") for i in range(DIM)],dtype=np.int64)
I256=torch.eye(256,dtype=torch.complex128)/256

def mm(A,B): return (A.astype(np.uint8)@B.astype(np.uint8))%2
def rank2(M):
    A=np.array(M,dtype=np.uint8)%2; rows,cols=A.shape; r=0
    for c in range(cols):
        piv=None
        for i in range(r,rows):
            if A[i,c]: piv=i; break
        if piv is None: continue
        A[[r,piv]]=A[[piv,r]]
        for i in range(rows):
            if i!=r and A[i,c]: A[i]^=A[r]
        r+=1
        if r==rows: break
    return r
def inv2(M): return rank2(M)==4
def sb(M): return mm(mm(M.T,J2),M)
def fullsup(x,z):
    for q in range(5):
        b=2*q
        if ((x>>b)&1)==0 and ((x>>(b+1))&1)==0 and ((z>>b)&1)==0 and ((z>>(b+1))&1)==0: return False
    return True

def build_V(seed):
    rng=np.random.default_rng(seed)
    while True:
        Ms=[rng.integers(0,2,(4,4)).astype(np.uint8) for _ in range(4)]
        if not all(inv2(M) for M in Ms): continue
        Q=np.zeros((4,4),dtype=np.uint8)
        for M in Ms: Q^=sb(M)
        if rank2(Q)!=4: continue
        found=None
        for _ in range(50000):
            S=rng.integers(0,2,(4,4)).astype(np.uint8)
            if inv2(S) and np.array_equal(sb(S),Q): found=S; break
        if found is None: continue
        Ms.append(found)
        gens=[]
        for j in range(4):
            x=0; z=0
            for q,M in enumerate(Ms):
                v=M[:,j]%2
                xq=int(v[0])|(int(v[1])<<1); zq=int(v[2])|(int(v[3])<<1)
                x|=xq<<(2*q); z|=zq<<(2*q)
            gens.append((x,z))
        # verify full support of all 15 nontrivial elements
        ok=True
        for a in range(1,16):
            x=0; z=0
            for j in range(4):
                if (a>>j)&1: x^=gens[j][0]; z^=gens[j][1]
            if not fullsup(x,z): ok=False; break
        if not ok: continue
        # projector
        def apply_left(g,M):
            x,z=g; c=1j**((x&z).bit_count()%4)
            sign=np.where((PC[IDX&z]&1)==0,1.0,-1.0)*c
            out=np.empty_like(M); out[IDX]=sign[:,None]*M[IDX^x]; return out
        P=np.eye(DIM,dtype=complex)
        for g in gens: P=P+apply_left(g,P)
        P/=16.0
        ev,evec=np.linalg.eigh(P)
        sel=ev>0.5
        if int(sel.sum())!=64: continue
        return evec[:,sel], gens, Ms

def score_np(T):
    d=devs_T(np.asarray(T)); return int((d<1e-10).sum()), float(d.sum())

def run_one(seed):
    t0=time.time()
    B,gens,Ms=build_V(seed)
    Bt=torch.tensor(B,dtype=torch.complex128)
    def loss_and_devs(H):
        U=torch.linalg.matrix_exp(1j*(H+H.conj().transpose(0,1)))
        T=(Bt@U/8.0).reshape((4,)*8)
        L=0.0; devs=[]
        for S in CUTS:
            comp=[k for k in range(8) if k not in S]
            M=T.permute(*S,*comp).reshape(256,256)
            R=M@M.conj().transpose(0,1)-I256
            d=(R.abs()**2).sum(); L=L+d; devs.append(float(d.detach()))
        return L,devs
    with torch.no_grad():
        L0,devs0=loss_and_devs(torch.zeros(64,64,dtype=torch.complex128))
    g0=sum(1 for x in devs0 if x<1e-10)
    torch.manual_seed(seed)
    H=torch.zeros(64,64,dtype=torch.complex128,requires_grad=True)
    opt=torch.optim.Adam([H],lr=0.02)
    for it in range(80):
        opt.zero_grad(); L,_=loss_and_devs(H); L.backward(); opt.step()
        if it==40:
            for gp in opt.param_groups: gp['lr']=0.005
    with torch.no_grad():
        L1,devs1=loss_and_devs(H)
    g1=sum(1 for x in devs1 if x<1e-10)
    print(f"V seed {seed}: U=I good {g0}/35 sumdev {float(L0):.4f} | after 80 Adam steps good {g1}/35 sumdev {float(L1):.4f}  ({time.time()-t0:.0f}s)", flush=True)
    return g0,g1,float(L0),float(L1)

t0=time.time()
res=[]
for seed in range(4):
    res.append(run_one(seed))
print("\nsummary (V seed: good at U=I, good after opt, sumdev I, sumdev opt):")
for i,r in enumerate(res): print(i, r)
print(f"total {time.time()-t0:.0f}s")
