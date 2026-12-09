import mpmath as mp, math
import terwilliger_lovasz as T

def comb(n,k): return int(mp.binomial(n,k))
def multinomial(n,i,j,k,l):
    return int(mp.factorial(n)/(mp.factorial(i)*mp.factorial(j)*mp.factorial(k)*mp.factorial(l)*mp.factorial(n-i-j-k-l)))
def gamma(i,j,t,p,n): return 3**(i+j-t)*2**(t-p)*multinomial(n,p,t-p,i-t,j-t)
def beta(i,j,k,m,t):
    return sum([comb(u,t)*comb(m-2*k,u-k)*comb(m-k-u,i-u)*comb(m-k-u,j-u)*(-1)**(t-u) for u in range(m+1)])
def alpha(i,j,t,p,a,k,n):
    s=0
    for g in range(p+1):
        s += (-1)**(a-g)*comb(a,g)*comb(t-a,p-g)*2**(t-a-p+g)
    return beta(i-a,j-a,k-a,n-a,t-a)*3**((1/2)*(i+j)-t)*s

for n,q in [(7,4)]:
    keys=T.II(q,n); bl=T.blocks_list(n)
    bad=0; checked=0
    for (i,j,t,p) in keys:
        rg=gamma(i,j,t,p,n); mg=T.gamma_coef(i,j,t,p,n,q)
        if abs(mg-rg)>1e-9: print("G",(i,j,t,p),mg,rg); bad+=1
        for (a,k) in bl:
            if not (0<=a<=k and k<=min(i,j)): continue
            # y sum uses a in [max(i,j)+k-n, k]
            if not (max(i,j)+k-n <= a <= k): continue
            ra=alpha(i,j,t,p,a,k,n); ma=T.alpha_coef(i,j,t,p,a,k,n,q)
            checked+=1
            if abs(ma-ra)>1e-8*max(1,abs(ra)):
                print("A",(i,j,t,p,a,k),ma,ra); bad+=1
                if bad>10: break
        if bad>10: break
    print("exhaustive coefficient check n,q=",n,q,"checked",checked,"bad",bad)

# constraint counts for the Lovasz dual
n,d=7,4
keys=T.II(4,n)
c1=sum(1 for (i,j,t,p) in keys if i!=0 and j!=0 and (t-p)%2==0 and (i+j-t-p)>=d)
c2=n-d+1
print("y=0 constraints:",c1," second set:",c2," total keys:",len(keys))

# check how many Y blocks and their indices used in y sums
bl=T.blocks_list(n); print("blocks:",len(bl),bl)
