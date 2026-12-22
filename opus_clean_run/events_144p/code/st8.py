import cv2,numpy as np,sys
# st8.py out clip a b x0 y0 x1 y1 scale [thr]
o,c=sys.argv[1:3];a,b,x0,y0,x1,y1=map(int,sys.argv[3:9]);k=int(sys.argv[9]);th=float(sys.argv[10]) if len(sys.argv)>10 else 7
cap=cv2.VideoCapture(f'spot8/{c}.mp4');F=[]
while True:
    r,f=cap.read()
    if not r:break
    F.append(f)
F=np.array(F);S=(F[...,1].astype(np.float32)*.5+F[...,2]*.5);N=len(F)
bg=F[(a+b)//2][y0:y1,x0:x1];im=cv2.resize(bg,None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC);im=(cv2.cvtColor(im,6)*.55).astype(np.uint8);im=cv2.cvtColor(im,8)
def col(t):return cv2.cvtColor(np.uint8([[[int((t-a)/(b-a+1e-6)*150),255,255]]]),cv2.COLOR_HSV2BGR)[0,0].tolist()
out={}
for t in range(a,b+1):
    A=[S[j] for j in range(max(0,t-7),t-1)];B=[S[j] for j in range(t+2,min(N,t+8))]
    A2=[S[j] for j in (t-1,) if j>=0];
    m=np.minimum(S[t]-np.median(A or B,0),S[t]-np.median(B or A,0));m=cv2.GaussianBlur(m,(0,0),.6)
    # compactness: subtract larger-scale average
    q=m-cv2.blur(np.maximum(m,0),(9,9))*1.6;L=[]
    q=q[y0:y1,x0:x1].copy()
    for _ in range(6):
        v=q.max()
        if v<th:break
        y,x=np.unravel_index(q.argmax(),q.shape);q[max(0,y-3):y+4,max(0,x-3):x+4]=0;L.append((x+x0,y+y0,int(v)))
        p=(int((x+.5)*k),int((y+.5)*k));cv2.circle(im,p,2,col(t),-1);cv2.putText(im,str(t),(p[0]+3,p[1]+3),0,.32,col(t),1)
    out[t]=L
for v in range((x0+9)//10*10,x1,10):cv2.putText(im,str(v),((v-x0)*k,9),0,.3,(255,255,255),1)
for v in range((y0+9)//10*10,y1,10):cv2.putText(im,str(v),(0,(v-y0)*k+4),0,.3,(255,255,255),1)
cv2.imwrite(o,im)
