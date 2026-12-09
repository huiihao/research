from itertools import combinations
subs=[]
for S in combinations(range(8),4):
    if tuple(sorted(set(range(8))-set(S))) not in subs: subs.append(S)
print('reps',len(subs))
for fail in [(0,2,3,5),(0,3,5,6),(1,4,6,7)]:
    good=[S for S in subs if S!=fail and tuple(sorted(set(range(8))-set(S)))!=fail]
    # equivalence: i~j if every good cut contains both or neither
    eq={}
    for i in range(8):
        eq[i]=set()
        for j in range(8):
            if all(((i in S)==(j in S)) for S in good): eq[i].add(j)
    classes=[]
    seen=set()
    for i in range(8):
        if i in seen: continue
        c=tuple(sorted(eq[i])); classes.append(c); seen|=set(c)
    print('fail',fail,'good cuts',len(good),'classes',classes)
    # For each class, is it split by fail?
    for c in classes:
        if len(c)>1:
            inside=[x for x in c if x in fail]; outside=[x for x in c if x not in fail]
            print('   nontrivial class',c,'inside',inside,'outside',outside)
