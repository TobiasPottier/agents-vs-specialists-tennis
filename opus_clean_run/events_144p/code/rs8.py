import cv2,numpy as np,sys
c,a0,b0=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]);W=int(sys.argv[4]) if len(sys.argv)>4 else 12
rng=np.random.default_rng(0);cap=cv2.VideoCapture(f'spot8/{c}.mp4');F=[]
while True:
    r,f=cap.read()
    if not r:break
    F.append(f)
F=np.array(F);S=F[...,1].astype(np.float32)*.5+F[...,2]*.5;N=len(F);Q=[]
for t in range(max(0,a0-1),min(N,b0+2)):
    nb=[S[j] for j in list(range(max(0,t-8),t-1))+list(range(t+2,min(N,t+9)))];sg=np.std(nb,0)
    d=S[t]-np.median(nb,0);g=cv2.GaussianBlur(d,(0,0),.6);act=cv2.blur(np.minimum(np.abs(d),30),(13,13));z=g/(1.0+.8*cv2.blur(sg,(3,3)))
    pk=(g==cv2.dilate(g,np.ones((3,3))))&(g>1.6)&(z>.9)&(act<4.5);y,x=np.nonzero(pk);v=z[y,x];o=np.argsort(-v)[:45]
    for i in o:
        if 1<y[i]<142 and 1<x[i]<254:
            w=np.maximum(g[y[i]-1:y[i]+2,x[i]-1:x[i]+2],0);s=w.sum();Q.append((t,x[i]+(w*[-1,0,1]).sum()/s,y[i]+(w*np.array([[-1],[0],[1]])).sum()/s,min(v[i],4)))
Q=np.array(Q);print('##',c);last=None
for s in range(a0,b0-W+2,4):
    q=Q[(Q[:,0]>=s)&(Q[:,0]<s+W)]
    if len(q)<20:continue
    best=(0,)
    for _ in range(8):
        i=rng.integers(0,len(q),(5000,3));tt=q[i,0];ok=(np.abs(tt[:,0]-tt[:,1])>1)&(np.abs(tt[:,1]-tt[:,2])>1)&(np.abs(tt[:,0]-tt[:,2])>1);i=i[ok];tt=q[i,0]-s
        A=np.stack([tt**2,tt,np.ones_like(tt)],-1);cx=np.linalg.solve(A,q[i,1][...,None])[...,0];cy=np.linalg.solve(A,q[i,2][...,None])[...,0]
        h=(np.abs(cx[:,0])<.12)&(np.abs(cy[:,0])<.35);cx,cy=cx[h],cy[h]
        ds=np.hypot(cx[:,0]*W*W+cx[:,1]*W,cy[:,0]*W*W+cy[:,1]*W);v0=np.hypot(cx[:,1]+cx[:,0]*W,cy[:,1]+cy[:,0]*W);h=(v0>.7)&(v0<14);cx,cy=cx[h],cy[h]
        if not len(cx):continue
        T=q[:,0]-s;px=cx@np.stack([T**2,T,np.ones_like(T)]);py=cy@np.stack([T**2,T,np.ones_like(T)]);e=np.hypot(px-q[:,1],py-q[:,2]);m=np.where(e<.9,q[:,3]*(1-e/1.4),0)
        sc=np.zeros(len(cx))
        for u in range(W):
            z=m[:,T==u]
            if z.shape[1]:sc+=z.max(1)
        k=sc.argmax()
        if sc[k]>best[0]:best=(sc[k],cx[k],cy[k],[(int(q[j,0]),round(float(q[j,1])),round(float(q[j,2]))) for j in np.nonzero(e[k]<.9)[0]])
    if best[0]>6:print(f'{s}-{s+W-1} {best[0]:.1f} n{len(set(p[0] for p in best[3]))}',' '.join(f'{t}({x},{y})' for t,x,y in best[3]))
