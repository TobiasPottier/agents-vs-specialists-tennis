import subprocess,numpy as np,sys
from scipy.signal import butter,sosfiltfilt,find_peaks
for c in ['E0%d'%i for i in range(1,9)]:
    fps=29.97 if int(c[2])<5 else 25.;a=np.frombuffer(subprocess.run(['C:/FFMPEG/ffmpeg.exe','-v','error','-i',f'spot8/{c}.mp4','-ac','1','-ar','22050','-f','f32le','-'],capture_output=True).stdout,np.float32)
    h=sosfiltfilt(butter(4,[1000,9500],'band',fs=22050,output='sos'),a);n=110;m=len(h)//n;L=np.log(np.sqrt((h[:m*n].reshape(m,n)**2).mean(1))+1e-5)
    d=np.array([L[i]-L[max(0,i-9):max(1,i-1)].mean() for i in range(m)]);p,_=find_peaks(d,height=.9,distance=14)
    print(c,' '.join(f'{i*n/22050*fps:.1f}:{d[i]:.1f}/{L[i]:.1f}' for i in p if 70<i*n/22050*fps<285))
