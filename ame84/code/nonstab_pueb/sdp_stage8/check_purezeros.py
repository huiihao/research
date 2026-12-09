"""Is the stage-1 'pure zeros' filter (require wt(a), wt(b), wt(a-b) in {0} u [d,7])
valid for the pair moment G_{a,b}=<psi|P(a)^dag P(b)|psi>?

For a pure code state of distance d: G_{a,b} = omega(a,b) * Tr(rho P(b-a)),
which vanishes iff 0 < wt(b-a) < d.  It does NOT vanish merely because
wt(a) or wt(b) is small.  Test on the known AME(4,4) state (n=4, d=3):
find pairs with wt(a) in {1,2} but wt(b-a) >= 3 and nonzero G.
Also test the AME(6,4) analogue if available (n=6, d=4).
"""
import numpy as np, itertools

X=np.array([[1 if (a+1)%4==b else 0 for b in range(4)] for a in range(4)],dtype=complex)
Z=np.diag([1,1j,-1,-1j]).astype(complex)
Wl={(a,b):np.linalg.matrix_power(X,a)@np.linalg.matrix_power(Z,b) for a in range(4) for b in range(4)}

def build_ame44():
    mul=[[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]]
    psi=np.zeros(4**4,dtype=complex)
    for x in range(4):
        for y in range(4):
            psi[((x*4+y)*4+(x^y))*4+(x*mul[2][y])]=0.25
    return psi

def Pmat(lab,n):
    out=np.array([[1.0+0j]])
    for s in range(n): out=np.kron(out,Wl[(lab[2*s],lab[2*s+1])])
    return out

def wt(lab):
    return sum(1 for s in range(len(lab)//2) if (lab[2*s],lab[2*s+1])!=(0,0))

def sub(l1,l2):
    return tuple((l1[i]-l2[i])%4 for i in range(len(l1)))

def add(l1,l2):
    return tuple((l1[i]+l2[i])%4 for i in range(len(l1)))

def rand_lab(n,rng,maxw=None):
    lab=[0]*(2*n); m=maxw or n; w=int(rng.integers(1,m+1)); sites=rng.choice(n,size=w,replace=False)
    for s in sites:
        a,b=int(rng.integers(4)),int(rng.integers(4))
        if a==0 and b==0: a=1
        lab[2*s],lab[2*s+1]=a,b
    return tuple(lab)

def test(psi,n,d,label):
    rng=np.random.default_rng(0)
    bad=[]  # pairs with small wt(a) but gate-allowed difference and nonzero G
    maxviol=0.0; count=0
    for _ in range(4000):
        a=rand_lab(n,rng); b=rand_lab(n,rng)
        wa,wb=wt(a),wt(b); wd=wt(sub(b,a))
        G=np.vdot(psi,Pmat(a,n).conj().T@(Pmat(b,n)@psi))
        # stage-1 filter would discard if wa in 1..d-1 or wb in 1..d-1 or wd in 1..d-1
        filtered = (0<wa<d) or (0<wb<d) or (0<wd<d)
        if filtered and abs(G)>1e-8:
            maxviol=max(maxviol,abs(G)); count+=1
            if len(bad)<5: bad.append((wa,wb,wd,abs(G)))
    print(f'{label}: n={n} d={d}; filtered-but-nonzero pairs: {count}/4000, max|G|={maxviol:.3e}')
    for rec in bad: print('   ',rec)
    return maxviol,count

psi=build_ame44()
test(psi,4,3,'AME(4,4)')

# AME(6,4): two copies of AME(4,4)? Not AME(6,4). Skip; instead test the
# near-solution 8-ququart two-block state restricted? Too heavy. Test instead
# the AME(4,4) with n=4, d=3 (valid control) and a random product state.
rng=np.random.default_rng(1)
prod=np.zeros(4**4,dtype=complex)
v0=rng.standard_normal(4)+1j*rng.standard_normal(4); v0/=np.linalg.norm(v0)
for x in range(4):
    for y in range(4):
        for z in range(4):
            for w in range(4):
                prod[((x*4+y)*4+z)*4+w]=v0[x]*v0[y]*v0[z]*v0[w]
test(prod,4,1,'product state (d=1, no filter expected)')
