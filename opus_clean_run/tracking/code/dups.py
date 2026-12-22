import subprocess,numpy as np,sys
for c in sys.argv[1:]:
    b=subprocess.run(['C:/FFMPEG/ffmpeg.exe','-v','error','-threads','2','-i',f'rv38/{c}.mp4','-vf','scale=640:360:flags=area,format=gray','-fps_mode','passthrough','-f','rawvideo','-'],capture_output=True).stdout
    f=np.frombuffer(b,np.uint8).reshape(-1,360,640).astype(np.int16)
    d=[]
    for i in range(1,len(f)):
        a=np.abs(f[i]-f[i-1]).astype(np.uint8); d.append(np.sort(a.ravel())[-400:].mean())
    d=np.array(d); n=len(d)
    ref=np.array([np.percentile(d[max(0,i-6):i+7],75) for i in range(n)])
    dup=np.r_[False,d<.4*ref]
    np.savez(f'dup/{c}.npz',d=d,dup=dup); print(c,len(f),'dup',dup.sum(),np.round(d[200:215],0).astype(int).tolist(),flush=True)
