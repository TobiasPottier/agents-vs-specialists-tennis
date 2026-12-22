import cv2,numpy as np,sys,csv,os
# usage: viz.py mode clip...   mode: over | crops
def fill(raw):
    n=len(raw);t=np.arange(n);ok=np.isfinite(raw[:,0]);o=raw.copy()
    if ok.any():
        for k in(0,1):o[:,k]=np.interp(t,t[ok],raw[ok,k])
    else:o[:]=[960,540]
    return o,ok
src=os.environ.get('TRK','trk'); os.makedirs('viz',exist_ok=True)
S=int(os.environ.get('CROP','32'))
for clip in sys.argv[1:]:
    z=np.load(f'{src}/{clip}.npz');raw=z['raw'];p,ok=fill(raw);n=len(raw)
    cap=cv2.VideoCapture(f'rv38/{clip}.mp4');tiles=[];ov=None
    for t in range(n):
        r,f=cap.read()
        if t==n//2: base=f.copy()
        x,y=p[t]; M=np.float32([[1,0,S-x],[0,1,S-y]])
        q=cv2.warpAffine(f,M,(2*S,2*S)); q=cv2.resize(q,(90,90),interpolation=cv2.INTER_CUBIC)
        col=((0,255,255) if 'how' not in z or z['how'][t]==1 else (0,255,0) if z['how'][t]==2 else (255,160,0)) if ok[t] else (0,0,255)
        for a in((45,0,45,8),(45,81,45,89),(0,45,8,45),(81,45,89,45)): cv2.line(q,a[:2],a[2:],col,1)
        cv2.putText(q,str(t),(2,11),0,.38,(0,0,0),3);cv2.putText(q,str(t),(2,11),0,.38,col,1)
        cv2.rectangle(q,(0,0),(89,89),(60,60,60) if ok[t] else (0,0,255),1);tiles.append(q)
    for s in range(0,n,300):
        g=tiles[s:s+300]
        while len(g)%25:g.append(np.zeros((90,90,3),np.uint8))
        cv2.imwrite(f'viz/{clip}_crops{s//300}.jpg',np.vstack([np.hstack(g[i:i+25]) for i in range(0,len(g),25)]),[1,88])
    im=(base*.6).astype(np.uint8)
    for t in range(n):
        if ok[t]:
            c=cv2.applyColorMap(np.uint8([[255*t/n]]),cv2.COLORMAP_JET)[0,0].tolist()
            cv2.circle(im,tuple(int(v) for v in p[t]),4,c,-1)
            if t%10==0:cv2.putText(im,str(t),(int(p[t,0])+6,int(p[t,1])),0,.55,(255,255,255),1)
    cv2.imwrite(f'viz/{clip}_over.jpg',im,[1,85])
