import numpy as np,sys,json,os
from numba import njit
rej=json.load(open('reject.json')) if os.path.exists('reject.json') else {}
def load(clip):
    f=f'cand2/{clip}.npz'
    z=np.load(f if os.path.exists(f) else f'cand/{clip}.npz'); c=z['c'].astype(float); C=z['C']; n=int(z['n'])
    LS=None
    if os.path.exists(f'pat/{clip}_s.npy'): LS=np.load(f'pat/{clip}_s.npy')
    f=f'dup/{clip}.npz'; dup=np.load(f)['dup'] if os.path.exists(f) else np.zeros(n,bool)
    c=c[~dup[c[:,0].astype(int)]]
    c=np.c_[c,np.clip(LS/5,-1.2,1.2) if LS is not None else np.full(len(c),9.)]
    # stabilised coords (frame 0 reference)
    P=np.zeros((len(c),2))
    for t in range(n):
        m=c[:,0]==t
        if m.any():
            q=np.linalg.inv(C[t])@np.c_[c[m,1:3],np.ones(m.sum())].T; P[m]=(q[:2]/q[2]).T
    u=np.cumsum(~dup)-1; c[:,0]=u[c[:,0].astype(int)]
    return c,C,n,P,u
def ballscore(c):
    if len(c) and c[0,-1]<5: return c[:,-1]
    pk,a,L,S,ang,b,g,r,dens=c[:,3:12].T
    s=np.clip(pk/25,0,1.2)
    s-=np.clip((S-11)/6,0,1.5)+np.clip((L-85)/40,0,1)+np.clip(dens*6,0,1.2)
    s-=np.clip((b-np.minimum(r,g)-25)/60,0,.6)   # bluish -> not a ball
    s-=np.clip((r-g-80)/60,0,.4)
    return s
def tracklets(c,P,n,fps):
    f=60/fps; s=ballscore(c); idx=[np.nonzero(c[:,0]==t)[0] for t in range(n)]
    good=s>-0.3; T=[]
    vmax=75*f if fps<40 else 75
    G=1.0*f*f
    seeds=[]
    for t in range(1,n-1):
        for i in idx[t]:
            if not good[i]: continue
            for j in idx[t+1]:
                if not good[j]: continue
                v=P[j]-P[i]; sp=np.hypot(*v)
                if sp>vmax or sp<.7: continue
                pr=P[i]-v
                if len(idx[t-1])==0: continue
                e=np.hypot(*(P[idx[t-1]]-pr).T)-0
                k=e.argmin(); h=idx[t-1][k]
                if good[h] and e[k]<1.5+.12*sp+.6*G: seeds.append((s[h]+s[i]+s[j]-e[k]/(3+.2*sp),h,i,j))
    seeds.sort(reverse=True); used={}
    def grow(ch,dr):
        miss=0;t=int(c[ch[-1] if dr>0 else ch[0],0])
        while True:
            t+=dr
            if t<0 or t>=n: break
            e=ch[-6:] if dr>0 else ch[:6]
            tt=c[e,0]-t; q=P[e]
            deg=2 if len(e)>=5 else 1
            w=np.ones(len(e))
            cf=[np.polyfit(tt,q[:,k],deg) for k in(0,1)]; pr=np.array([cf[0][-1],cf[1][-1]]); v=np.hypot(cf[0][-2],cf[1][-2])
            tol=(2+.10*v+.5*G)*(1+.5*miss)
            ii=idx[t]
            if len(ii):
                d=np.hypot(*(P[ii]-pr).T); sc=np.where(good[ii]|(s[ii]>-1),d/tol-.35*s[ii],99); sc[d>tol]=99
                k=sc.argmin()
                if sc[k]<99:
                    ch=ch+[ii[k]] if dr>0 else [ii[k]]+ch; miss=0; continue
            miss+=1
            if miss>(3 if fps<40 else 5): break
        return ch
    for sc,h,i,j in seeds:
        if h in used or i in used or j in used: continue
        ch=grow(grow([h,i,j],1),-1)
        if len(ch)<4: continue
        ch=np.array(ch); q=P[ch]; path=np.hypot(*np.diff(q,axis=0).T).sum(); ext=np.hypot(*np.ptp(q,axis=0))
        if ext<8: continue
        # smoothness residual from local quadratics
        res=np.hypot(*(q[2:]-2*q[1:-1]+q[:-2]).T) if len(ch)>2 else np.zeros(1)
        sm=np.median(res)/(1+.1*path/len(ch)+G)
        score=np.clip(s[ch],-1,1.2).sum()+.25*len(ch)-sm*.35*len(ch)+min(ext/200,2)-1
        if score>0: score*=.35+.65*min(1,ext/(len(ch)*2.0*f))
        for x in ch: used[x]=1
        T.append((score,ch))
    return T,s
def link(T,c,P,n,fps):
    T=[x for x in T if x[0]>0]; T.sort(key=lambda x:c[x[1][0],0]); m=len(T)
    vmax=70*(60/fps); best=np.zeros(m); prev=-np.ones(m,int)
    st=[int(c[x[1][0],0]) for x in T]; en=[int(c[x[1][-1],0]) for x in T]
    for b in range(m):
        best[b]=T[b][0]
        for a in range(m):
            if a==b or st[a]>=st[b]: continue
            ov=en[a]-st[b]+1
            if ov>4: continue
            dt=max(st[b]-en[a],1); d=np.hypot(*(P[T[b][1][0]]-P[T[a][1][-1]]))
            if d>vmax*dt+20: continue
            cost=.4*(d/(vmax*dt+20))*4+.03*dt*fps**0*25/fps*2+max(ov,0)*1
            # long jump over small gap is suspicious
            if d>60 and dt*60/fps<8: cost+=min(d/60,4)*.5
            v=best[a]+T[b][0]-cost
            if v>best[b]: best[b]=v;prev[b]=a
    if m==0: return []
    k=int(best.argmax()); out=[]
    while k>=0: out.append(k);k=prev[k]
    return [T[k] for k in out[::-1]]
def run(clip,fps):
    c,C,N,P,u=load(clip); n=u[-1]+1; fps=fps*n/N; fps=25 if fps<30 else fps
    R=rej.get(clip,[]) 
    if R:
        inv=np.array([np.nonzero(u==k)[0][0] for k in range(n)]); of=inv[c[:,0].astype(int)]; k=np.ones(len(c),bool)
        for r in R:
            m=(of>=r[0])&(of<=r[1])
            if len(r)>2: m&=(c[:,1]>=r[2])&(c[:,2]>=r[3])&(c[:,1]<=r[4])&(c[:,2]<=r[5])
            k&=~m
        c=c[k];P=P[k]
    T,s=tracklets(c,P,n,fps); L=link(T,c,P,n,fps)
    raw=np.full((n,2),np.nan); seg=np.full(n,-1); rs=np.zeros(n)
    for k,(sc,ch) in enumerate(L):
        for i in ch:
            t=int(c[i,0])
            if seg[t]<0 or s[i]>rs[t]: raw[t]=c[i,1:3];seg[t]=k;rs[t]=s[i]
    return raw[u],seg[u],rs[u],L,c,P,C,N,np.array([np.nonzero(u==k)[0][0] for k in range(n)])
if __name__=='__main__':
    import csv,os
    inp={r['clip']:float(r['fps']) for r in csv.DictReader(open('rv38/inputs.csv'))}
    os.makedirs('trk',exist_ok=True)
    for clip in sys.argv[1:]:
        raw,seg,rs,L,c,P,C,n,inv=run(clip,inp[clip])
        np.savez('trk/'+clip+'.npz',raw=raw,seg=seg,rs=rs,C=C)
        print(clip,n,'covered %.2f'%np.isfinite(raw[:,0]).mean(),' '.join(f'{inv[int(c[ch[0],0])]}-{inv[int(c[ch[-1],0])]}({sc:.0f})' for sc,ch in L),flush=True)
