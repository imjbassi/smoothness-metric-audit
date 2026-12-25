"""Independent TED. Quaternions handled with own algebra (no scipy Rotation, no repo import)."""
import sys, h5py, numpy as np, csv
from multiprocessing import Pool
from scipy.stats import binom
try:
    from fastdtw import fastdtw
except ImportError: fastdtw=None
_B={}
def bern(K,n):
    if (K,n) not in _B:
        t=np.linspace(0,1,n); _B[K,n]=np.stack([binom.pmf(i,K,t) for i in range(K+1)],1)
    return _B[K,n]
def env_simple(x):            # as described by the repo (K0=10, mean resid + .1 K/n)
    n=len(x); I=sorted({int(v) for v in np.linspace(0,n-1,min(10,n))}); best=(np.inf,None)
    for _ in range(20):
        c=bern(len(I)-1,n)@x[I]; d=np.sqrt(((x-c)**2).sum(1)); s=d.mean()+.1*len(I)/n
        if s<best[0]: best=(s,c)
        j=int(d.argmax())
        if j in I or len(I)>=n: break
        I=sorted(I+[j])
    return best[1]
def env_alg1(x,K0,eps):       # RINSE Alg.1 score A+P, A_budget=0, no corridor fallback
    n=len(x); I=sorted({int(v) for v in np.linspace(0,n-1,min(K0,n))}); best=(np.inf,None)
    for _ in range(20):
        c=bern(len(I)-1,n)@x[I]; d=np.sqrt(((x-c)**2).sum(1)); s=d.sum()/(n-1)+(np.maximum(0,d-eps)**2).sum()
        if s<best[0]: best=(s,c)
        j=int(d.argmax())
        if d[j]<=0 or j in I: break
        I=sorted(I+[j])
    return best[1]
def smooth_q(Q,seg,w=(-2,-1,0,1)):   # Karcher mean on S^3 by log/exp at current estimate; permutation-invariant
    T=len(Q); out=np.empty_like(Q)
    for s,e in seg:
        for t in range(s,e):
            W=Q[[t+o for o in w if s<=t+o<e]]; W=W*np.where(W@Q[t]<0,-1,1)[:,None]; m=Q[t]
            for _ in range(8):
                c=np.clip(W@m,-1,1); a=np.arccos(c); u=W-c[:,None]*m; nn=np.linalg.norm(u,axis=1)
                v=(u*np.where(nn>1e-14,a/np.maximum(nn,1e-14),1)[:,None]).mean(0); h=np.linalg.norm(v)
                if h<1e-14: break
                m=np.cos(h)*m+np.sin(h)*v/h; m/=np.linalg.norm(m)
            out[t]=m
    return out
def segs(width,rule):
    if rule=='none': return [(0,len(width))]
    th=(width.max()+width.min())/2 if rule=='mid' else rule
    c=width<th; b=[0]+[i for i in range(1,len(c)) if c[i]!=c[i-1]]+[len(c)]
    return list(zip(b[:-1],b[1:]))
def cont(Q):
    Q=Q/np.linalg.norm(Q,axis=1,keepdims=True); s=np.where((Q[1:]*Q[:-1]).sum(1)<0,-1,1)
    return Q*np.concatenate([[1],np.cumprod(s)])[:,None]
def dtw_exact(C):
    n,m=C.shape; D=[[np.inf]*(m+1) for _ in range(n+1)]; L=[[0]*(m+1) for _ in range(n+1)]; D[0][0]=0.; C=C.tolist()
    for i in range(1,n+1):
        Dp,Dc,Lp,Lc,ci=D[i-1],D[i],L[i-1],L[i],C[i-1]
        for j in range(1,m+1):
            a,b,c=Dp[j-1],Dp[j],Dc[j-1]
            if a<=b and a<=c: Dc[j]=a+ci[j-1]; Lc[j]=Lp[j-1]+1
            elif b<=c: Dc[j]=b+ci[j-1]; Lc[j]=Lp[j]+1
            else: Dc[j]=c+ci[j-1]; Lc[j]=Lc[j-1]+1
    return D[n][m]/L[n][m]
def score(P,Q,seg,alg=False,exact=False,w=.25):
    E=P.copy()
    for s,e in seg:
        n=e-s
        if n<4: continue
        m=max(2,int(.2*n)); reg=[(s,s+m,1)]+([(s+m,e-m,0)] if n>2*m else [])+[(e-m,e,1)]
        for a,b,dense in reg:
            if b-a<4: continue
            E[a:b]=env_alg1(P[a:b],10 if dense else 12,.1 if dense else .05) if alg else env_simple(P[a:b])
    Q=cont(Q); S=smooth_q(Q,seg); S=S*np.where((S*Q).sum(1)<0,-1,1)[:,None]
    if exact:
        C=np.sqrt(((P[:,None]-E[None])**2).sum(2)+(w*2*np.arccos(np.clip(abs(Q@S.T),0,1)))**2); return dtw_exact(C)
    def cost(a,b):
        d=np.hypot(np.linalg.norm(a[3:]),0)*np.linalg.norm(b[3:]); th=2*np.arccos(min(1.,abs(np.dot(a[3:],b[3:]))/d))
        return np.sqrt(((a[:3]-b[:3])**2).sum()+(w*th)**2)
    d,p=fastdtw(np.c_[P,Q],np.c_[E,S],dist=cost); return d/len(p)
def one(j):
    k,P,Q,G,rw,extra=j; w=np.abs(G[:,0]-G[:,1]); seg=segs(w,'mid'); T=len(P)
    r=dict(demo=k,T=T,final=float(rw[-1]>0),anyr=float(rw.max()>0),tier=extra,nseg=len(seg),wmin=w.min(),wmax=w.max())
    if fastdtw: r['simple']=score(P,Q,seg)
    if T<=1100: r['simple_exact']=score(P,Q,seg,exact=True)
    r['alg1_exact']=score(P,Q,seg,alg=True,exact=True)
    if T<=150:
        for t in (.04,.05,.06,.07): r[f'w{t}']=score(P,Q,segs(w,t))if fastdtw else score(P,Q,segs(w,t),exact=True)
        r['none']=score(P,Q,segs(w,'none'),exact=True)
    r['perm']=score(P,Q[:,[3,0,1,2]],seg,exact=True) if T<=1100 and int(k.split("_")[1])%10==0 else np.nan
    v=np.linalg.norm(np.diff(P,axis=0),axis=1)/.05; L=np.log(abs(np.fft.rfft(v))+1e-5); df=1/(len(v)*.05)
    r['sal']=np.sqrt(df**2+np.diff(L)**2).sum()
    vv=np.diff(P,axis=0)/.05; r['jerk']=np.linalg.norm(np.diff(vv,2,axis=0)/.05**2,axis=1).mean(); r['path']=np.linalg.norm(np.diff(P,axis=0),axis=1).sum()
    nf=2**int(np.ceil(np.log2(len(v)))+4); M=abs(np.fft.fft(v,nf)); f=np.arange(nf)*20/nf; M=M/M.max(); k_=f<=10; f,M=f[k_],M[k_]; i=np.where(M>=.05)[0]; f,M=f[i[0]:i[-1]+1],M[i[0]:i[-1]+1]
    r['sparc']=np.hypot(np.diff(f)/(f[-1]-f[0]),np.diff(M)).sum()
    return r
if __name__=='__main__':
    src,out=sys.argv[1:3]; J=[]
    with h5py.File(src,'r') as f:
        tier={}
        if 'mask' in f and 'better' in f['mask']:
            for i,n in enumerate(('worse','okay','better')):
                for d in f['mask'][n][:]: tier[d.decode()]=i
        for k in f['data']:
            o=f['data'][k]['obs']; J.append((k,o['robot0_eef_pos'][:].astype(float),o['robot0_eef_quat'][:].astype(float),o['robot0_gripper_qpos'][:],f['data'][k]['rewards'][:],tier.get(k,-1)))
    with Pool(2) as p: R=p.map(one,J,chunksize=4)
    c=list(dict.fromkeys(x for r in R for x in r))
    with open(out,'w',newline='') as h:
        w=csv.DictWriter(h,c); w.writeheader(); w.writerows(R)
    print('ok',len(R))
