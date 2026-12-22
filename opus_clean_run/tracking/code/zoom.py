# zoom.py out clip half scale cols spec...   spec: a-b[/step][@x,y]  ; centre = tracked/interp or fixed
import cv2,numpy as np,sys,os
out,clip,h,sc,cols=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5])
d=os.environ.get('VID','rv38')
want={}
for s in sys.argv[6:]:
    q=None
    if '@' in s:s,xy=s.split('@');q=tuple(map(float,xy.split(',')))
    st=1
    if '/' in s:s,st=s.split('/')
    a,b=(s.split('-')+[s])[:2]
    for t in range(int(a),int(b)+1,int(st)):want[t]=q
f=f'ref/{clip}.npz'
if os.path.exists(f):
    raw=np.load(f)['raw'];ok=np.isfinite(raw[:,0]);T=np.arange(len(raw));I=np.c_[[np.interp(T,T[ok],raw[ok,k]) for k in(0,1)]].T
cap=cv2.VideoCapture(f'{d}/{clip}.mp4');t=0;ti=[]
while t<=max(want):
    r,im=cap.read()
    if t in want:
        x,y=want[t] or I[t];x,y=round(x),round(y);x0,y0=x-h,y-h
        q=cv2.warpAffine(im,np.float32([[1,0,-x0],[0,1,-y0]]),(2*h,2*h));q=cv2.resize(q,None,fx=sc,fy=sc,interpolation=cv2.INTER_CUBIC)
        g=10 if h<=40 else 20 if h<=80 else 50
        for v in range(-(-x0//g)*g,x0+2*h,g):
            X=(v-x0)*sc;cv2.line(q,(X,0),(X,4),(255,255,0),1)
            if v%(2*g)==0:cv2.putText(q,str(v),(X-10,2*h*sc-4),0,.34,(255,255,0),1);cv2.line(q,(X,2*h*sc-16),(X,2*h*sc-20),(255,255,0),1)
        for v in range(-(-y0//g)*g,y0+2*h,g):
            Y=(v-y0)*sc;cv2.line(q,(0,Y),(4,Y),(255,255,0),1)
            if v%(2*g)==0:cv2.putText(q,str(v),(6,Y+4),0,.34,(255,255,0),1)
        cv2.putText(q,str(t),(2*h*sc-40,14),0,.5,(0,0,255),1)
        if os.path.exists(f) and ok[t] and abs(raw[t,0]-x)<h and abs(raw[t,1]-y)<h:
            cv2.circle(q,(int((raw[t,0]-x0+.5)*sc),int((raw[t,1]-y0+.5)*sc)),9,(255,0,255),1)
        cv2.rectangle(q,(0,0),(2*h*sc-1,2*h*sc-1),(90,90,90),1);ti.append(q)
    t+=1
while len(ti)%cols:ti.append(np.zeros_like(ti[0]))
cv2.imwrite(out,np.vstack([np.hstack(ti[i:i+cols]) for i in range(0,len(ti),cols)]),[1,90])
