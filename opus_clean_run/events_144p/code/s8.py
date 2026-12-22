import cv2,numpy as np,sys
# s8.py out clip a b cols scale x0 y0 x1 y1 [step]
o,c=sys.argv[1:3];a,b,n=map(int,sys.argv[3:6]);k=float(sys.argv[6]);x0,y0,x1,y1=map(int,sys.argv[7:11]);st=int(sys.argv[11]) if len(sys.argv)>11 else 1
cap=cv2.VideoCapture(f'spot8/{c}.mp4');F=[]
while True:
    r,f=cap.read()
    if not r:break
    F.append(f)
T=[]
G=[cv2.cvtColor(f,6).astype(np.int16) for f in F]
for t in range(a,min(b,len(F)-1)+1,st):
    nb=[G[j] for j in (t-4,t-3,t-2,t+2,t+3,t+4) if 0<=j<len(F)];d=np.clip(G[t]-np.median(nb,0),0,60)
    f=F[t].astype(np.float32);f[...,2]+=d*2.2;f[...,1]+=d*.6;f=np.clip(f,0,255).astype(np.uint8)[y0:y1,x0:x1]
    q=cv2.resize(f,None,fx=k,fy=k,interpolation=cv2.INTER_CUBIC);cv2.putText(q,str(t),(3,16),0,.55,(0,0,0),3);cv2.putText(q,str(t),(3,16),0,.55,(0,255,255),1);cv2.rectangle(q,(0,0),(q.shape[1]-1,q.shape[0]-1),(0,0,0),1);T.append(q)
while len(T)%n:T.append(np.zeros_like(T[0]))
cv2.imwrite(o,np.vstack([np.hstack(T[i:i+n]) for i in range(0,len(T),n)]),[1,92])
