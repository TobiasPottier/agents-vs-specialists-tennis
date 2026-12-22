import cv2,numpy as np,sys,os,torch,torch.nn as nn
torch.set_num_threads(2);cv2.setNumThreads(1)
L=[];i=5
for o in(24,48,64):L+=[nn.Conv2d(i,o,3,padding=1),nn.BatchNorm2d(o),nn.ReLU(),nn.Conv2d(o,o,3,padding=1),nn.BatchNorm2d(o),nn.ReLU(),nn.MaxPool2d(2)];i=o
m=nn.Sequential(*L,nn.Flatten(),nn.Linear(64*25,64),nn.ReLU(),nn.Dropout(.4),nn.Linear(64,1));m.load_state_dict(torch.load('ball_patch.pt',map_location='cpu'));m.eval()
rng=lambda I:' '.join(f'{a}-{b}' if a!=b else str(a) for a,b in I)
def runs(ix):
    r=[]
    for t in ix:
        if r and t-r[-1][1]<=1:r[-1][1]=t
        else:r.append([t,t])
    return r
for c in sys.argv[1:]:
    z=np.load(f'ref/{c}.npz');raw=z['raw'];how=z['how'];N=len(raw);f=f'dup/{c}.npz';dup=np.load(f)['dup'] if os.path.exists(f) else np.zeros(N,bool)
    inv=np.nonzero(~dup)[0];P=raw[inv];n=len(inv);ok=np.isfinite(P[:,0]);h=20
    cap=cv2.VideoCapture(f'rv38/{c}.mp4');X=np.zeros((n,5,40,40),np.uint8);pv=cu=None;k=-1
    pad=lambda a:cv2.copyMakeBorder(a,h+1,h+1,h+1,h+1,cv2.BORDER_REPLICATE);g=lambda a:cv2.cvtColor(a,cv2.COLOR_BGR2GRAY).astype(np.int16)
    def emit(p,q,nx,k):
        if not ok[k]:return
        x,y=int(round(P[k,0]))+1,int(round(P[k,1]))+1;s=np.s_[y:y+40,x:x+40];B=pad(q)[s];X[k,:3]=B.transpose(2,0,1);G=g(B)
        for j,o in((3,p),(4,nx)):X[k,j]=128 if o is None else np.clip((G-g(pad(o)[s]))//2+128,0,255)
    for t in range(N):
        fr=cap.read()[1]
        if dup[t]:continue
        if cu is not None:emit(pv,cu,fr,k)
        pv,cu=cu,fr;k+=1
    emit(pv,cu,None,k)
    with torch.no_grad():s=m((torch.from_numpy(X).float()-128)/64)[:,0].numpy()
    low=[int(inv[t]) for t in range(n) if ok[t] and s[t]<-1 and how[inv[t]]!=3]
    kink=[]
    for t in range(1,n-1):
        if ok[t-1:t+2].all():
            a=np.hypot(*(P[t-1]-2*P[t]+P[t+1]));v=max(np.hypot(*(P[t]-P[t-1])),np.hypot(*(P[t+1]-P[t])))
            if a>max(14,.9*v) and a>25:kink.append(int(inv[t]))
    print(c,'| LOW',rng(runs(low)),'| KINK',rng(runs(kink)),'| NONE',rng(runs(np.nonzero(~np.isfinite(raw[:,0]))[0].tolist())),flush=True)
