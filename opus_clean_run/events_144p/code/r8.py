import cv2,numpy as np,sys
# r8.py out clip a b cols scale x0 y0 x1 y1 : amplified residual (bright=lighter than temporal bg) over faint court
o,c=sys.argv[1:3];a,b,n=map(int,sys.argv[3:6]);k=float(sys.argv[6]);x0,y0,x1,y1=map(int,sys.argv[7:11])
cap=cv2.VideoCapture(f'spot8/{c}.mp4');F=[]
while True:
    r,f=cap.read()
    if not r:break
    F.append(f)
F=np.array(F);S=(F[...,1].astype(np.float32)*.5+F[...,2]*.5);N=len(F);T=[]
for t in range(a,min(b,N-1)+1):
    nb=[S[j] for j in list(range(max(0,t-9),t-1))+list(range(t+2,min(N,t+10)))]
    d=S[t]-np.median(nb,0);d=cv2.GaussianBlur(d,(0,0),.55)
    base=S[t]*.22;im=np.stack([base+np.clip(-d,0,40)*4,base+np.clip(d-1.5,0,40)*9,base+np.clip(d-1.5,0,40)*9],-1)
    q=cv2.resize(np.clip(im,0,255).astype(np.uint8)[y0:y1,x0:x1],None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC);cv2.putText(q,str(t),(2,12),0,.42,(255,255,255),1);cv2.rectangle(q,(0,0),(q.shape[1]-1,q.shape[0]-1),(110,110,110),1)
    for v in range((x0+19)//20*20,x1,20):cv2.line(q,(int((v-x0)*k),q.shape[0]-4),(int((v-x0)*k),q.shape[0]),(0,255,0),1)
    for v in range((y0+19)//20*20,y1,20):cv2.line(q,(0,int((v-y0)*k)),(4,int((v-y0)*k)),(0,255,0),1)
    T.append(q)
while len(T)%n:T.append(np.zeros_like(T[0]))
cv2.imwrite(o,np.vstack([np.hstack(T[i:i+n]) for i in range(0,len(T),n)]))
