import cv2,numpy as np,sys,csv,os,json
cv2.setNumThreads(2)
inp={r['clip']:float(r['fps']) for r in csv.DictReader(open('rv38/inputs.csv'))}
J=lambda f:json.load(open(f)) if os.path.exists(f) else {}
drop,man,nowalk=J('drop.json'),J('manual.json'),J('nowalk.json')
SM=(np.array([[0,.5,.5]],np.float32))
for clip in sys.argv[1:]:
    z=np.load(f'trk/{clip}.npz');raw=z['raw'].copy();C=z['C'];N=len(raw)
    f=f'dup/{clip}.npz';dup=np.load(f)['dup'] if os.path.exists(f) else np.zeros(N,bool)
    u=np.cumsum(~dup)-1;inv=np.nonzero(~dup)[0];n=len(inv);fps=inp[clip]*n/N;ks=[1,3] if fps<40 else [2,5]
    how=np.where(np.isfinite(raw[:,0]),1,0)     # 1 auto, 2 refill, 3 manual
    for a,b in drop.get(clip,[]): raw[a:b+1]=np.nan;how[a:b+1]=0
    for t,x,y in man.get(clip,[]):
        for q in range(N):
            if u[q]==u[t]: raw[q]=(x,y);how[q]=3
    block=np.zeros(N,bool)
    for a,b in nowalk.get(clip,[]): block[a:b+1]=True
    P=raw[inv].copy();H=how[inv].copy();B=block[inv];CC=C[inv]
    cap=cv2.VideoCapture(f'rv38/{clip}.mp4');S=[]
    for t in range(N):
        ok,fr=cap.read()
        if not dup[t]: S.append(cv2.transform(fr,SM))
    I=np.eye(3)
    def win(j,t,x0,y0,w,h):
        M=CC[t]@np.linalg.inv(CC[j]); T=np.array([[1,0,-x0],[0,1,-y0],[0,0,1.]])
        fl=cv2.INTER_LINEAR if np.abs(M-I).max()>1e-9 else cv2.INTER_NEAREST
        return cv2.warpPerspective(S[j],T@M,(w,h),flags=fl,borderMode=cv2.BORDER_REPLICATE)
    def look(t,pr,tol):
        R=int(tol+45);x0,y0=int(pr[0])-R,int(pr[1])-R;w=2*R+1
        s=win(t,t,x0,y0,w,w);M=None
        for k in ks:
            d=None
            for o in(-k,k):
                if 0<=t+o<n:
                    e=cv2.subtract(s,cv2.dilate(win(t+o,t,x0,y0,w,w),np.ones((3,3),np.uint8)));d=e if d is None else cv2.min(d,e)
            if d is not None:M=d if M is None else cv2.max(M,d)
        D=M.astype(np.float32);A=cv2.GaussianBlur(D,(0,0),1.8)-cv2.GaussianBlur(D,(0,0),10)
        nl,lab,st,_=cv2.connectedComponentsWithStats((A>2).astype(np.uint8));best=None
        for i in range(1,nl):
            x,y,ww,hh,a=st[i]
            if a<6 or a>1200:continue
            v=A[y:y+hh,x:x+ww]*(lab[y:y+hh,x:x+ww]==i);pk=v.max()
            if pk<3:continue
            yy,xx=np.nonzero(v>pk*.35);q=v[yy,xx];W=q.sum();cx,cy=(xx*q).sum()/W,(yy*q).sum()/W
            cxx=((xx-cx)**2*q).sum()/W;cyy=((yy-cy)**2*q).sum()/W;cxy=((xx-cx)*(yy-cy)*q).sum()/W
            mn=4*np.sqrt(max((cxx+cyy)/2-np.sqrt(((cxx-cyy)/2)**2+cxy**2),0))
            if mn>15:continue
            px,py=x0+x+cx,y0+y+cy;d=np.hypot(px-pr[0],py-pr[1])
            if d>tol or not(0<=px<1920 and 0<=py<1080):continue
            sc=min(pk,20)/20-d/tol
            if best is None or sc>best[0]:best=(sc,px,py)
        return best
    have=np.isfinite(P[:,0])
    for dr in(1,-1):
        for t0 in (range(n) if dr>0 else range(n-1,-1,-1)):
            t=t0
            if not have[t] or not(0<=t+dr<n) or have[t+dr]:continue
            miss=0;t+=dr
            while 0<=t<n and not have[t] and miss<4 and not B[t]:
                e=[j for j in range(t-dr*9,t,dr) if 0<=j<n and have[j]][-6:]
                if len(e)<3:break
                # break history at sharp discontinuities is implicit in short window
                Q=np.array([(lambda v:v[:2]/v[2])(CC[t]@np.linalg.inv(CC[j])@np.r_[P[j],1]) for j in e]);tt=np.array(e)-t
                dg=2 if len(e)>=5 else 1
                cf=[np.polyfit(tt,Q[:,k],dg) for k in(0,1)];pr=np.array([cf[0][-1],cf[1][-1]]);v=np.hypot(cf[0][-2],cf[1][-2])
                if not(-5<pr[0]<1925 and -5<pr[1]<1085):break
                r=look(t,pr,(4+.2*v)*(1+.4*miss))
                if r:P[t]=r[1:];H[t]=2;have[t]=True;miss=0
                else:miss+=1
                t+=dr
    raw=P[u];how=H[u];raw[how==0]=np.nan
    np.savez(f'ref/{clip}.npz',raw=raw,how=how,C=C)
    g=np.isfinite(raw[:,0]);print(clip,'auto',(how==1).sum(),'refill',(how==2).sum(),'none',(~g).sum(),flush=True)
