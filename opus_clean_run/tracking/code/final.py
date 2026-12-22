import numpy as np,csv,json,os
inp=list(csv.DictReader(open('rv38/inputs.csv')));B=json.load(open('blank.json'))
rows=[];tot={}
for r in inp:
    c=r['clip'];N=int(r['frames']);z=np.load(f'ref/{c}.npz');raw=z['raw'];how=z['how'];assert len(raw)==N
    f=f'dup/{c}.npz';dup=np.load(f)['dup'] if os.path.exists(f) else np.zeros(N,bool)
    u=np.cumsum(~dup)-1;inv=np.nonzero(~dup)[0];n=len(inv);fps=float(r['fps'])*n/N;P=raw[inv].copy();H=how[inv].copy()
    ok=np.isfinite(P[:,0]);bl=np.zeros(N,bool)
    for a,b in B.get(c,[]):bl[a:b+1]=True
    bl=bl[inv];ok&=~bl;P[~ok]=np.nan;Q=P.copy();S=np.where(ok,np.where(H==3,'reviewed','measured'),'none').astype(object);K=np.where(ok,np.where(H==1,.93,np.where(H==2,.8,.8)),0.)
    # isolated outliers: both-sided cubic prediction disagrees while neighbours are mutually consistent
    fix=0
    for t in range(2,n-2):
        if ok[t-2:t+3].all() and H[t]!=3:
            pr=(-P[t-2]+4*P[t-1]+4*P[t+1]-P[t+2])/6;e=np.hypot(*(P[t]-pr));v=np.hypot(*(P[t+1]-P[t-1]))/2
            l=np.hypot(*(P[t-2]-3*P[t-1]+3*P[t+1]-P[t+2]))
            if e>max(4,.2*v) and l<max(3,.12*v):Q[t]=pr;S[t]='estimated';K[t]=.6;fix+=1
    lim=int(round(.5*fps));t=0
    ix=np.nonzero(ok)[0]
    for a,b in zip(ix[:-1],ix[1:]):
        g=b-a-1
        if g<1 or g>lim or bl[a+1:b].any():continue
        tt=np.arange(a+1,b);L=P[a]+(P[b]-P[a])*((tt-a)/(b-a))[:,None]
        if g>=2:
            ea=[j for j in range(max(0,a-5),a+1) if ok[j]];eb=[j for j in range(b,min(n,b+6)) if ok[j]]
            if len(ea)>=4 and len(eb)>=4:
                T=np.arange(a,b+1);d=1
                F=np.c_[[np.polyval(np.polyfit(np.array(ea[-4:])-a,P[ea[-4:],k],d),T-a) for k in(0,1)]].T;G=np.c_[[np.polyval(np.polyfit(np.array(eb[:4])-b,P[eb[:4],k],d),T-b) for k in(0,1)]].T
                D=np.hypot(*(F-G).T);k=D.argmin()
                if 0<k<len(T)-1 and D[k]<12+.1*np.hypot(*(P[b]-P[a])):
                    m=(F[k]+G[k])/2;L=np.array([P[a]+(m-P[a])*(q-a)/k if q-a<=k else m+(P[b]-m)*(q-a-k)/(len(T)-1-k) for q in tt])
        Q[tt]=L;S[tt]='estimated';K[tt]=max(.25,.75-.045*g*25/fps)
    # isolated scores: short fragments are weaker
    for t in range(N):
        i=u[t];p,q=P[i],Q[i]
        def F2(v,m):return '' if not np.isfinite(v) else f'{min(max(v,0),m):.2f}'
        rows.append([c,t,F2(p[0],1919),F2(p[1],1079),F2(q[0],1919),F2(q[1],1079),S[i],f'{K[i]:.2f}'])
    s=S[u];tot[c]={k:int((s==k).sum()) for k in('measured','reviewed','estimated','none')};print(c,N,tot[c],'outliers fixed',fix)
os.makedirs('../outputs/rv38',exist_ok=True)
with open('../outputs/rv38/tracks.csv','w',newline='') as f:w=csv.writer(f);w.writerow('clip,frame,u,v,clean_u,clean_v,src,confidence'.split(','));w.writerows(rows)
json.dump(tot,open('totals.json','w'));print(len(rows),sum(int(r['frames']) for r in inp),{k:sum(v[k] for v in tot.values()) for k in('measured','reviewed','estimated','none')})
