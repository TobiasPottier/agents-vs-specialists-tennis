import cv2,numpy as np,subprocess,sys,json
from scipy.signal import butter,sosfiltfilt
FF='C:/FFMPEG/ffmpeg.exe';out={}
for c in sys.argv[1:]:
    cap=cv2.VideoCapture(f'spot8/{c}.mp4');fps=cap.get(5);F=[]
    while True:
        r,f=cap.read()
        if not r:break
        F.append(f)
    F=np.array(F);N=len(F);g=np.array([cv2.cvtColor(f,6) for f in F]).astype(np.int16)
    d=np.array([np.abs(g[i]-g[i-1]).mean() if i else 0 for i in range(N)]);cut=[i for i in range(N) if d[i]>18]
    a=subprocess.run([FF,'-v','error','-i',f'spot8/{c}.mp4','-ac','1','-ar','22050','-f','f32le','-'],capture_output=True).stdout;a=np.frombuffer(a,np.float32)
    h=sosfiltfilt(butter(4,[1500,9000],'band',fs=22050,output='sos'),a);w=64;e=np.sqrt(np.convolve(h**2,np.ones(w)/w,'same'))+1e-5
    L=np.log(e);b=np.array([np.median(L[max(0,i-6000):i+6000]) for i in range(0,len(L),200)]);b=np.interp(np.arange(len(L)),np.arange(0,len(L),200),b)
    on=L-np.minimum.accumulate(L[::-1])[::-1]*0-np.concatenate([np.full(450,L[0]),L[:-450]])
    ons=[];s=L-b;x=on.copy()
    while len(ons)<14:
        i=int(x.argmax())
        if x[i]<1.0:break
        j=max(0,i-300)+int(np.argmax(np.diff(L[max(0,i-300):i+100:20])))*20;ons.append((round(j/22050*fps,1),round(float(x[i]),1),round(float(s[max(0,i-50):i+200].max()),1)));x[max(0,i-1800):i+1800]=-9
    ons.sort()
    # plot
    K=7;W=N*K;H=144*5;im=np.full((H+130,W,3),25,np.uint8)
    bounds=[0]+cut+[N]
    for t in range(1,N-1):
        if t in cut or t+1 in cut:continue
        D=[]
        for k in(1,2):
            if t-k<0 or t+k>=N or any(t-k<q<=t+k for q in cut):continue
            D.append(np.minimum(g[t]-g[t-k],g[t]-g[t+k]))
        if not D:continue
        m=np.max(D,0).clip(0).astype(np.uint8);m=cv2.GaussianBlur(m,(3,3),0)
        for _ in range(22):
            v=m.max()
            if v<6:break
            y,x_=np.unravel_index(m.argmax(),m.shape);m[max(0,y-3):y+4,max(0,x_-3):x_+4]=0
            hue=np.uint8([[[int(x_/256*170),220,min(255,90+int(v)*6)]]]);col=cv2.cvtColor(hue,cv2.COLOR_HSV2BGR)[0,0].tolist()
            cv2.circle(im,(t*K+3,y*5+2),2 if v<14 else 3,col,-1)
    for t in range(0,N,10):
        cv2.line(im,(t*K+3,0),(t*K+3,H),(60,60,60),1);cv2.putText(im,str(t),(t*K-6,H-4),0,.42,(200,200,200),1)
    for y in range(0,144,20):cv2.putText(im,str(y),(0,y*5+10),0,.35,(120,120,120),1)
    for q in cut:cv2.line(im,(q*K,0),(q*K,H),(0,0,255),2)
    p=np.array([L[int(i/K/fps*22050):int((i+1)/K/fps*22050)+1].max() if int(i/K/fps*22050)<len(L) else L.min() for i in range(W)]);p=(p-p.min())/np.ptp(p)
    for i in range(W):cv2.line(im,(i,H+128),(i,H+128-int(p[i]*110)),(120,200,120),1)
    for t,s1,s2 in ons:
        cv2.line(im,(int(t*K)+3,H+18),(int(t*K)+3,H+128),(0,0,255),1);cv2.putText(im,f'{t}',(int(t*K)-10,H+14),0,.4,(80,80,255),1)
    cv2.imwrite(f'v8/p_{c}.png',im);print(c,N,round(fps,2),'cuts',cut,'onsets(frame,rise,level)',ons,flush=True)
