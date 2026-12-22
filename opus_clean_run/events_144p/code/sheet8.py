import cv2,numpy as np,sys
# sheet8.py out clip start end step cols scale [x0 y0 x1 y1]
o,c,a,b,s,n,k=sys.argv[1:8];a,b,s,n=map(int,(a,b,s,n));k=float(k);R=list(map(int,sys.argv[8:12])) or [0,0,256,144]
cap=cv2.VideoCapture(f'spot8/{c}.mp4');T=[];t=0
while True:
    r,f=cap.read()
    if not r or t>b:break
    if t>=a and (t-a)%s==0:
        q=cv2.resize(f[R[1]:R[3],R[0]:R[2]],None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC);cv2.putText(q,str(t),(3,14),0,.5,(0,0,0),3);cv2.putText(q,str(t),(3,14),0,.5,(0,255,255),1);cv2.rectangle(q,(0,0),(q.shape[1]-1,q.shape[0]-1),(0,0,0),1);T.append(q)
    t+=1
while len(T)%n:T.append(np.zeros_like(T[0]))
cv2.imwrite(o,np.vstack([np.hstack(T[i:i+n]) for i in range(0,len(T),n)]),[1,92])
