import numpy as np, itertools, sys

def mincost_cube(S, verbose=False):
    # cube tensors 0..7; legs per vertex: slot0=boundary, slots1..3 = directions 0,1,2
    # leg-end id: 4*v + slot
    # internal legs: slots 1..3 for each v (24)
    internal=[]
    legside={}  # leg-end -> ('b',bit) for boundary
    for v in range(8):
        internal.append((v,1)); internal.append((v,2)); internal.append((v,3))
        legside[(v,0)]= 1 if v in S else 0   # 1 = L, 0 = R
    idx={le:i for i,le in enumerate(internal)}
    bonds=[]
    for v in range(8):
        for d in range(3):
            w=v^(1<<d)
            if v<w:
                # direction d corresponds to bit d; slot index = d+1
                bonds.append(((v,d+1),(w,d+1)))
    M=len(internal)
    best=99; bestasg=None
    # chunk over assignments
    chunk=1<<18
    for start in range(0,1<<M,chunk):
        rng=np.arange(start,min(start+chunk,1<<M),dtype=np.uint32)
        bits=((rng[:,None]>>np.arange(M,dtype=np.uint32)[None,:])&1).astype(np.int8)
        cost=np.zeros(len(rng),dtype=np.int16)
        for v in range(8):
            l=legside[(v,0)]+bits[:,idx[(v,1)]]+bits[:,idx[(v,2)]]+bits[:,idx[(v,3)]]
            cost+=np.minimum(l,4-l)
        for a,b in bonds:
            cost+=(bits[:,idx[a]]!=bits[:,idx[b]])
        j=int(np.argmin(cost))
        if cost[j]<best:
            best=int(cost[j]); bestasg=[int(x) for x in bits[j]]
        if best==0: break
    return best,bestasg

def mincost_generic_topo(tensors, boundary_attach, bonds, S, maxbits=24):
    # tensors: list of leg counts; boundary_attach: list of (tensor, legslot, party)
    # bonds: list of ((t,slot),(t,slot))
    pass

if __name__=='__main__':
    # validate on cube Fano cut {0,1,2,3}
    for S in [{0,1,2,3},{0,1,4,5},{0,2,4,6}]:
        b,a=mincost_cube(S)
        print('cube cut',S,'mincost',b,'rank bound 4^%d=%d'%(b,4**b))
