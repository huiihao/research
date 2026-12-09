import networkx as nx, numpy as np, time, sys
from itertools import combinations
INF=10**6
def sample_topology(T,rng):
    half=[(t,l) for t in range(T) for l in range(4)]
    ext=set(rng.choice(len(half),8,replace=False).tolist())
    internal=[i for i in range(len(half)) if i not in ext]
    rng.shuffle(internal)
    bonds=[(internal[2*k],internal[2*k+1]) for k in range(len(internal)//2)]
    ext_list=sorted(ext)
    phys=ext_list[:5]; log=ext_list[5:]
    return half,bonds,phys,log
def mincut_for_cut(T,bonds,half,physA,physB,log):
    G=nx.Graph()
    G.add_nodes_from(range(T)); G.add_node('s'); G.add_node('t')
    for a,b in bonds:
        t1,_=half[a]; t2,_=half[b]
        if t1!=t2:
            if G.has_edge(t1,t2): G[t1][t2]['capacity']+=1
            else: G.add_edge(t1,t2,capacity=1)
    for i in physA: G.add_edge('s',half[i][0],capacity=INF)
    for i in physB+log: G.add_edge(half[i][0],'t',capacity=INF)
    if not nx.has_path(G,'s','t'): return 0
    val,_=nx.maximum_flow(G,'s','t')
    return val
def screen(T,bonds,half,phys,log):
    outs=[]
    for A in combinations(range(5),4):
        setA=[phys[i] for i in A]; setB=[phys[i] for i in range(5) if i not in A]
        mc=mincut_for_cut(T,bonds,half,setA,setB,log)
        outs.append(mc)
    return min(outs),outs
if __name__=='__main__':
    rng=np.random.default_rng(0)
    for T in [5,6,7]:
        t0=time.time(); found=0; trials=5000; passes=[]
        for _ in range(trials):
            half,bonds,phys,log=sample_topology(T,rng)
            mn,outs=screen(T,bonds,half,phys,log)
            if mn>=4:
                found+=1; passes.append((half,bonds,phys,log,outs))
        print(f'T={T} trials={trials} pass={found} rate={found/trials:.2e} time={time.time()-t0:.1f}s',flush=True)
        for p in passes[:2]:
            half,bonds,phys,log,outs=p
            print('  example bonds',[ (half[a],half[b]) for a,b in bonds],'phys',[half[i] for i in phys],'log',[half[i] for i in log],'cuts',outs,flush=True)
