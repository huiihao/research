"""Compare my alpha/beta/gamma implementation against a verbatim transcription
of the public functions in fun_dual.py (treated as data, not executed).
"""
import mpmath as mp
import math, random
import terwilliger_lovasz as T

# --- transcription of public fun_dual.py formulas ---
def comb(n, k):
    return int(mp.binomial(n, k))

def multinomial(n,i,j,k,l):
    return int(mp.factorial(n)/(mp.factorial(i)*mp.factorial(j)*mp.factorial(k)*mp.factorial(l)*mp.factorial(n-i-j-k-l)))

def gamma(i,j,t,p,n):
    return 3**(i+j-t)*2**(t-p)*multinomial(n,p,t-p,i-t,j-t)

def beta(i,j,k,m,t):
    return sum([comb(u,t)*comb(m-2*k,u-k)*comb(m-k-u,i-u)*comb(m-k-u,j-u)*(-1)**(t-u) for u in range(m+1)])

def alpha(i,j,t,p,a,k,n):
    s=0
    for g in range(p+1):
        s += (-1)**(a-g)*comb(a,g)*comb(t-a,p-g)*2**(t-a-p+g)
    return beta(i-a,j-a,k-a,n-a,t-a)*3**((1/2)*(i+j)-t)*s
# -------------------------------------------------------

n=7
keys=T.II(4,n)
bad=0
for _ in range(5000):
    i,j,t,p=random.choice(keys)
    a=random.randint(0,min(i,j)); k=random.randint(a,(n+a)//2)
    if k<a or a>k: continue
    mg=T.gamma_coef(i,j,t,p,n,4); rg=gamma(i,j,t,p,n)
    if abs(mg-rg)>1e-9:
        print("GAMMA mismatch",(i,j,t,p),mg,rg); bad+=1; break
    ma=T.alpha_coef(i,j,t,p,a,k,n,4); ra=alpha(i,j,t,p,a,k,n)
    if abs(ma-ra)>1e-8*max(1,abs(ra)):
        print("ALPHA mismatch",(i,j,t,p,a,k),ma,ra); bad+=1; break
    mb=T.beta_coef(i-a,j-a,k-a,n-a,t-a); rb=beta(i-a,j-a,k-a,n-a,t-a)
    if mb!=rb:
        print("BETA mismatch",(i,j,k,n,t),mb,rb); bad+=1; break
print("random comparison done, bad =",bad)

# check mpmath binomial edge cases
for (aa,bb) in [(2,-1),(2,5),(-1,2),(0,0),(3,2)]:
    try:
        print("mp.binomial",aa,bb,"=",mp.binomial(aa,bb), " math:", T.binom(aa,bb))
    except Exception as e:
        print("mp err",aa,bb,e)
