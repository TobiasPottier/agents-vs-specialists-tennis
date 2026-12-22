import cv2,numpy as np,sys
c=sys.argv[1];cap=cv2.VideoCapture(f'spot8/{c}.mp4');F=[]
while True:
    r,f=cap.read()
    if not r:break
    F.append(f)
F=np.array(F);S=F[...,1].astype(np.float32)*.5+F[...,2]*.5;N=len(F);C=[]
for t in range(N):
    A=[S[j] for j in range(max(0,t-6),t-1)] or [S[t]];B=[S[j] for j in range(t+2,min(N,t+7))] or [S[t]]
    m=np.minimum(S[t]-np.median(A,0),S[t]-np.median(B,0));g=cv2.GaussianBlur(m,(0,0),.7);q=g-cv2.blur(np.maximum(g,0),(9,9))*1.3
    pk=(q==cv2.dilate(q,np.ones((3,3))))&(q>2.2);y,x=np.nonzero(pk);v=q[y,x];o=np.argsort(-v)[:70];L=[]
    for i in o:
        a,b=y[i],x[i]
        if 0<a<143 and 0<b<255:
            w=np.maximum(g[a-1:a+2,b-1:b+2],0);W=w.sum()+1e-6;L.append((b+(w*[-1,0,1]).sum()/W,a+(w*np.array([[-1],[0],[1]])).sum()/W,v[i]))
    C.append(np.array(L).reshape(-1,3))
T=[];used=[np.zeros(len(a),bool) for a in C];seeds=[]
for t in range(1,N-1):
    for i,p in enumerate(C[t]):
        for j,q in enumerate(C[t+1]):
            d=q[:2]-p[:2];sp=np.hypot(*d)
            if not .6<sp<16:continue
            if len(C[t-1])==0:continue
            e=np.hypot(*(C[t-1][:,:2]-(p[:2]-d)).T);k=e.argmin()
            if e[k]<.7+.12*sp:seeds.append((min(p[2],q[2],C[t-1][k,2])+.3*sp-e[k],t,k,i,j))
seeds.sort(reverse=True)
for s,t,k,i,j in seeds:
    if used[t-1][k] or used[t][i] or used[t+1][j]:continue
    ch={t-1:k,t:i,t+1:j}
    for dr in(1,-1):
        u=(max(ch) if dr>0 else min(ch))+dr;miss=0
        while 0<=u<N and miss<3:
            K=sorted(ch,key=lambda z:abs(z-u))[:5];P=np.array([C[z][ch[z]][:2] for z in K]);dt=np.array(K)-u
            pr=[np.polyfit(dt,P[:,a],1 if len(K)<4 else 2 if len(K)>4 else 1)[-1] for a in(0,1)];v=np.hypot(*(P[0]-P[1]))/abs(K[0]-K[1])
            if len(C[u]):
                e=np.hypot(*(C[u][:,:2]-pr).T);z=e.argmin()
                if e[z]<(1+.14*v)*(1+.4*miss):ch[u]=z;miss=0;u+=dr;continue
            miss+=1;u+=dr
    K=sorted(ch);P=np.array([C[z][ch[z]] for z in K]);n=len(K)
    if n<5:continue
    path=np.hypot(*(P[-1,:2]-P[0,:2]));sp=path/(K[-1]-K[0]);sm=np.median(np.hypot(*(P[2:,:2]-2*P[1:-1,:2]+P[:-2,:2]).T))
    if sp<.7 or path<7:continue
    for z in K:used[z][ch[z]]=True
    T.append((K[0],n*min(sp,4)/(1+2*sm),K,P,sp,sm))
T.sort(key=lambda a:a[0]);print('##',c)
for a,sc,K,P,sp,sm in T:
    if sc<4:continue
    s=max(1,len(K)//9);print(f'{K[0]}-{K[-1]} n{len(K)} v{sp:.1f} sm{sm:.1f} sc{sc:.0f}:',' '.join(f'{K[i]}({P[i,0]:.0f},{P[i,1]:.0f})' for i in sorted(set(list(range(0,len(K),s))+[len(K)-1]))))
