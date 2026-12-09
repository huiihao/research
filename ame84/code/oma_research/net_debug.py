import numpy as np
rng=np.random.default_rng(0)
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
slots=[(v,l) for v in range(6) for l in range(4)]
perm=rng.permutation(24); phys=list(perm[:8]); rest=list(perm[8:])
labels={}
for k,slot in enumerate(phys): labels[slots[slot]]=str(k)
for b in range(8):
    a1,a2=rest[2*b],rest[2*b+1]
    labels[slots[a1]]=str(8+b); labels[slots[a2]]=str(8+b)
subs=[]
for v in range(6):
    subs.append(''.join(labels[(v,l)] for l in range(4)))
    print('tensor',v,'subscript',subs[-1])
out='01234567'
print('out',out)
try:
    st=np.einsum(np.tile(psi,(1,1,1,1,1,1)),*sum([[psi,s] for s in subs],[]),out,optimize='greedy')
    print('shape',st.shape,'norm',np.linalg.norm(st))
except Exception as e:
    print('ERROR',repr(e))
# simpler: contract first two tensors
try:
    s1=subs[0]; s2=subs[1]
    # find shared labels
    print('shared',set(s1)&set(s2))
except Exception as e: print(e)
