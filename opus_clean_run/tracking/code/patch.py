import cv2,numpy as np,sys,os
cv2.setNumThreads(1);h=20
for clip in sys.argv[1:]:
    f=f'cand2/{clip}.npz';z=np.load(f if os.path.exists(f) else f'cand/{clip}.npz');c=z['c'];N=int(z['n'])
    f=f'dup/{clip}.npz';dup=np.load(f)['dup'] if os.path.exists(f) else np.zeros(N,bool)
    c=c[~dup[c[:,0].astype(int)]];out=np.zeros((len(c),5,2*h,2*h),np.uint8)
    by={};
    for i,t in enumerate(c[:,0].astype(int)):by.setdefault(t,[]).append(i)
    cap=cv2.VideoCapture(f'rv38/{clip}.mp4');prev=cur=None;ct=None
    def emit(p,cu,nx,t):
        P=lambda a:cv2.copyMakeBorder(a,h+1,h+1,h+1,h+1,cv2.BORDER_REPLICATE)
        g=lambda a:cv2.cvtColor(a,cv2.COLOR_BGR2GRAY)
        z=np.full(cu.shape[:2],128,np.uint8);d=lambda o:z if o is None else np.clip((g(cu).astype(np.int16)-g(o))//2+128,0,255).astype(np.uint8)
        B,d1,d2=P(cu),P(d(p)),P(d(nx))
        for i in by.get(t,[]):
            x,y=int(round(float(c[i,1])))+1,int(round(float(c[i,2])))+1
            s=np.s_[y:y+2*h,x:x+2*h];out[i,:3]=B[s].transpose(2,0,1);out[i,3]=d1[s];out[i,4]=d2[s]
    for t in range(N):
        ok,fr=cap.read()
        if dup[t]:continue
        if cur is not None:emit(prev,cur,fr,ct)
        prev,cur,ct=cur,fr,t
    emit(prev,cur,None,ct);np.savez(f'pat/{clip}.npz',p=out,c=c);print(clip,len(c),flush=True)
