import numpy as np, itertools

def cost_for_assignment(sides, boundary_sides, bond_pairs, tensor_legs):
    # sides: array over internal leg ids (0/1). boundary_sides: dict legkey->0/1
    l={}
    for v,legs in tensor_legs.items():
        cnt=0
        for key in legs:
            cnt+=boundary_sides[key] if key in boundary_sides else sides[key]
        l[v]=cnt
    cost=sum(min(x,4-x) for x in l.values())
    for a,b in bond_pairs:
        cost+= (sides[a]!=sides[b])
    return cost

# near-solution topology
# tensors: 'A' legs A0..A3 ; 'B' legs B0..B3 ; U0..U3 with legs (a_i,b_i, party i, party i+4)
tensor_legs={'A':['A%d'%i for i in range(4)], 'B':['B%d'%i for i in range(4)]}
for i in range(4):
    tensor_legs['U%d'%i]=['a%d'%i,'b%d'%i,'p%d'%i,'p%d'%(i+4)]
bond_pairs=[('A%d'%i,'a%d'%i) for i in range(4)]+[('B%d'%i,'b%d'%i) for i in range(4)]
internal=[x for pair in bond_pairs for x in pair]
idx={x:j for j,x in enumerate(internal)}
M=len(internal); print('internal legs',M)
S={0,2,3,5}
boundary={}
for v in range(8):
    boundary['p%d'%v]= 1 if v in S else 0
best=99; barg=None
for bits in range(1<<M):
    sides={internal[j]: (bits>>j)&1 for j in range(M)}
    c=cost_for_assignment(sides,boundary,bond_pairs,tensor_legs)
    if c<best: best=c; barg=bits
print('near-solution cut',S,'mincost',best,'rank bound',4**best)
# cube validation of model on a NON-fano cut where rank observed 256: e.g. {0,1,2,4}
