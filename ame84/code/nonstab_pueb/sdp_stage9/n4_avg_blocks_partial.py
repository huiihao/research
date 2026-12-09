import numpy as np, itertools, time, sys
src=open('n4_blocks_test.py').read()
cut=src.index('tests=[(0,0,0,0)')
exec(src[:cut])
gam=np.load('n4_ame44_gamma_avg.npy')
mults=list(itertools.combinations_with_replacement(range(16),4))
nz=[j for j in range(len(mults)) if abs(gam[j])>1e-13]
start=int(sys.argv[1]); end=int(sys.argv[2])
# precompute block site classes
binfo=[]
for counts,parts,mval,dval in blocks:
    cls=site_class(counts)
    sites_by_class=[[s for s in range(4) if cls[s]==a] for a in range(5)]
    binfo.append((sites_by_class,parts,mval,dval))
Xacc=[np.zeros((mval,mval),dtype=complex) for counts,parts,mval,dval in blocks]
t0=time.time()
for ii in range(start,min(end,len(nz))):
    j=nz[ii]; mult=mults[j]; g=gam[j]
    perms=list(distinct_perms(mult))
    for bi,(sites_by_class,parts,mval,dval) in enumerate(binfo):
        acc=None
        for perm in perms:
            Y=None
            for a in range(5):
                sites=sites_by_class[a]
                if not sites: continue
                Xa=class_op(a,parts[a],tuple(perm[s] for s in sites))
                Y=Xa if Y is None else np.kron(Y,Xa)
            acc=Y if acc is None else acc+Y
        Xacc[bi]+=g*acc
    if (ii-start)%150==0: print('  %d/%d t=%.0f'%(ii-start,min(end,len(nz))-start,time.time()-t0),flush=True)
print('done %d orbitals in %.1f s'%(min(end,len(nz))-start,time.time()-t0))
np.save('n4_avg_blocks_part_%d_%d.npy'%(start,min(end,len(nz))),np.array(Xacc,dtype=object),allow_pickle=True)
print('saved part')
