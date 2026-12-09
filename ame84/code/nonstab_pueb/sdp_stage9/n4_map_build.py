"""Gate 1 build: per-orbital block matrices X_rho(j) for the allowed n=4 orbitals.

Usage: python n4_map_build.py START END
Saves n4_orbb/{START}_{END}.npy (object array of length END-START, each entry a
108-element object array of block matrices in the standard block order).
"""
import numpy as np, itertools, time, sys, os
src=open('n4_blocks_test.py').read()
cut=src.index('tests=[(0,0,0,0)')
exec(src[:cut])
# allowed orbitals
mults=list(itertools.combinations_with_replacement(range(16),4))
def allowed(mult,delta=3,n=4):
    ca=sum(1 for t in mult if lorbits[t][0][0]==(0,0)); cb=sum(1 for t in mult if lorbits[t][0][1]==(0,0)); cab=sum(1 for t in mult if lorbits[t][0][0]==lorbits[t][0][1])
    wa=n-ca; wb=n-cb; wd=n-cab
    return not ((0<wa<delta) or (0<wb<delta) or (0<wd<delta))
# lorbits/inv are defined in the exec'd prefix? inv is defined there? re-derive
def det(A): return (A[0][0]*A[1][1]-A[0][1]*A[1][0])%4
def mm(A,B): return tuple(tuple(sum(A[i][k]*B[k][j] for k in range(2))%4 for j in range(2)) for i in range(2))
J=((0,1),(3,0))
def is_sp(A):
    AT=tuple(zip(*A)); return mm(mm(AT,J),A)==tuple(tuple(x%4 for x in r) for r in J)
labels=[(a,b) for a in range(4) for b in range(4)]
Sp=[A for A in [((a,b),(c,d)) for a,b,c,d in itertools.product(range(4),repeat=4)] if det(A)%2==1 and is_sp(A)]
def act(A,v): return ((A[0][0]*v[0]+A[0][1]*v[1])%4,(A[1][0]*v[0]+A[1][1]*v[1])%4)
seen=set(); lorbits2=[]
for a in labels:
    for b in labels:
        if (a,b) in seen: continue
        o=set((act(S,a),act(S,b)) for S in Sp); seen|=o; lorbits2.append(sorted(o))
inv2=[(o[0][0]==(0,0),o[0][1]==(0,0),o[0][0]==o[0][1]) for o in lorbits2]
def allowed2(mult,delta=3,n=4):
    ca=sum(1 for t in mult if inv2[t][0]); cb=sum(1 for t in mult if inv2[t][1]); cab=sum(1 for t in mult if inv2[t][2])
    wa=n-ca; wb=n-cb; wd=n-cab
    return not ((0<wa<delta) or (0<wb<delta) or (0<wd<delta))
allowed_list=[j for j,m in enumerate(mults) if allowed2(m)]
start=int(sys.argv[1]); end=int(sys.argv[2]); end=min(end,len(allowed_list))
print('allowed orbitals',len(allowed_list),'range',start,end)
binfo=[]
for counts,parts,mval,dval in blocks:
    cls=site_class(counts)
    sites_by_class=[[s for s in range(4) if cls[s]==a] for a in range(5)]
    binfo.append((sites_by_class,parts,mval,dval))
out=[]
t0=time.time()
for ii in range(start,end):
    j=allowed_list[ii]; mult=mults[j]
    perms=list(distinct_perms(mult))
    row=[]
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
        row.append(acc)
    out.append(np.array(row,dtype=object))
    if (ii-start)%150==0: print('  %d/%d t=%.0f'%(ii-start,end-start,time.time()-t0),flush=True)
print('built %d orbitals in %.1f s'%(end-start,time.time()-t0))
os.makedirs('n4_orbb',exist_ok=True)
np.save('n4_orbb/%d_%d.npy'%(start,end),np.array(out,dtype=object),allow_pickle=True)
print('saved n4_orbb/%d_%d.npy'%(start,end))
