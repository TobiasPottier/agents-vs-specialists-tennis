import cv2,numpy as np,sys,time,json
src,out,fps=sys.argv[1],sys.argv[2],float(sys.argv[3])
cv2.setNumThreads(2)
ks=[2,5] if fps>40 else [1,3]
K=max(ks); t0=time.time()
cap=cv2.VideoCapture(src); DUP=np.load(sys.argv[4])['dup']; orig=[]; pos=[0]
def feats(f):
    g=cv2.resize(cv2.cvtColor(f,cv2.COLOR_BGR2GRAY),(960,540),interpolation=cv2.INTER_AREA); return g
buf={};grays={};Hs=[np.eye(3)];rows=[];dups=[];n=0;eof=False
def sig(f):  # yellow-ball channel
    return cv2.transform(f,np.array([[0,.5,.5]],np.float32))
def step(a,b):
    p=cv2.goodFeaturesToTrack(a,400,.01,12)
    if p is None: return np.eye(3)
    q,st,_=cv2.calcOpticalFlowPyrLK(a,b,p,None,winSize=(21,21),maxLevel=3)
    ok=st.ravel()==1; p=p[ok].reshape(-1,2)*2+.5; q=q[ok].reshape(-1,2)*2+.5
    if len(p)<20: return np.eye(3)
    if np.median(np.abs(p-q).max(1))<.12: return np.eye(3)
    H,_=cv2.findHomography(p,q,cv2.RANSAC,1.0); return H if H is not None else np.eye(3)
C={} # cumulative: frame0->t
def read():
    global n,eof
    while True:
        ok,f=cap.read()
        if not ok: eof=True; return
        i=pos[0]; pos[0]+=1
        if not DUP[i]: orig.append(i); break
    g=feats(f); s=sig(f)
    if n==0: C[0]=np.eye(3)
    else:
        C[n]=step(grays[n-1],g)@C[n-1]; C[n]/=C[n][2,2]
        dups.append(float(cv2.absdiff(g,grays[n-1]).mean()))
    buf[n]=(f,s);grays[n]=g;n+=1
t=0
while True:
    while not eof and n<=t+K: read()
    if t>=n: break
    f,s=buf[t]
    M=None
    for k in ks:
        d=None
        for o in (-k,k):
            j=t+o
            if j not in buf: continue
            H=C[t]@np.linalg.inv(C[j])
            q=buf[j][1]
            if np.abs(H-np.eye(3)).max()>1e-9: q=cv2.warpPerspective(q,H,(1920,1080),borderMode=cv2.BORDER_REPLICATE)
            # local max of neighbour suppresses edge jitter
            e=cv2.subtract(s,cv2.dilate(q,np.ones((3,3),np.uint8)))
            d=e if d is None else cv2.min(d,e)
        if d is not None: M=d if M is None else cv2.max(M,d)
    D=M.astype(np.float32)
    A=cv2.GaussianBlur(D,(0,0),1.5)-cv2.GaussianBlur(D,(0,0),9)
    b=(A>4).astype(np.uint8)
    nl,lab,st,cen=cv2.connectedComponentsWithStats(b,connectivity=8)
    c=[]
    for i in np.argsort(-st[1:,4])[:400]+1 if nl>1 else []:
        x,y,w,h,a=st[i]
        if a<6 or a>1500 or w>130 or h>130: continue
        r=lab[y:y+h,x:x+w]==i; v=A[y:y+h,x:x+w]*r
        pk=v.max()
        if pk<6: continue
        yy,xx=np.nonzero(v>pk*.35); ww=v[yy,xx]; W=ww.sum()
        cx=(xx*ww).sum()/W; cy=(yy*ww).sum()/W
        cxx=((xx-cx)**2*ww).sum()/W+.08; cyy=((yy-cy)**2*ww).sum()/W+.08; cxy=((xx-cx)*(yy-cy)*ww).sum()/W
        tr=(cxx+cyy)/2; de=np.sqrt(((cxx-cyy)/2)**2+cxy**2)
        L=4*np.sqrt(tr+de); S=4*np.sqrt(max(tr-de,.01)); ang=.5*np.arctan2(2*cxy,cxx-cyy)
        col=f[y:y+h,x:x+w][yy,xx].astype(np.float32); col=(col*ww[:,None]).sum(0)/W
        # density of other motion nearby
        X0,Y0,X1,Y1=max(x-20,0),max(y-20,0),x+w+20,y+h+20
        dens=(b[Y0:Y1,X0:X1].sum()-a)/((Y1-Y0)*(X1-X0))
        c.append((t,x+cx,y+cy,pk,a,L,S,ang,*col,dens))
    c.sort(key=lambda r:-r[3]*(1/(1+4*r[11]*3)))
    rows+=c[:60]
    if t-K in buf: del buf[t-K]
    t+=1
R=np.array(rows,np.float32); R[:,0]=np.array(orig)[R[:,0].astype(int)]
CC=np.array([C[i] for i in range(n)])[np.cumsum(~DUP)-1]
np.savez_compressed(out,c=R,C=CC,dups=np.array(dups),n=len(DUP))
m=np.array([C[i] for i in range(n)]); p=np.array([[960,540,1.]]).T; q=m@p; q=(q[:,:2]/q[:,2:])[:,:,0]
print(src[-7:-4],n,'cand/frame %.1f'%(len(rows)/n),'cam range',np.ptp(q,0).round(1),'dups',(np.array(dups)<.05).sum(),'t %.0f'%(time.time()-t0),flush=True)
