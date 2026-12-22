import torch,numpy as np,torch.nn as nn,time,glob,sys,json
torch.manual_seed(0);np.random.seed(0);dv='cuda' if torch.cuda.is_available() else 'cpu'
good=json.load(open('good.json'));bad=json.load(open('bad.json'))
X=[];Y=[];G=[]
for clip in sorted(set(good)|set(bad)):
    z=np.load(f'pat/{clip}.npz');p=z['p'];c=z['c'];r=np.load(f'ref/{clip}.npz')['raw'];t=c[:,0].astype(int)
    d=np.hypot(c[:,1]-r[t,0],c[:,2]-r[t,1]);inr=lambda R:np.any([(t>=a)&(t<=b) for a,b in R] or [np.zeros(len(t),bool)],0)
    g=inr(good.get(clip,[]));b=inr(bad.get(clip,[]))
    pos=g&(d<4);neg=(g&(d>25))|(b&(d<4))
    X+= [p[pos],p[neg]];Y+=[np.ones(pos.sum()),np.zeros(neg.sum())];G+=[clip]*(pos.sum()+neg.sum());print(clip,pos.sum(),neg.sum())
X=torch.from_numpy(np.concatenate(X));Y=torch.from_numpy(np.concatenate(Y)).float();G=np.array(G)
def net():
    L=[];i=5
    for o in(24,48,64):L+=[nn.Conv2d(i,o,3,padding=1),nn.BatchNorm2d(o),nn.ReLU(),nn.Conv2d(o,o,3,padding=1),nn.BatchNorm2d(o),nn.ReLU(),nn.MaxPool2d(2)];i=o
    return nn.Sequential(*L,nn.Flatten(),nn.Linear(64*25,64),nn.ReLU(),nn.Dropout(.4),nn.Linear(64,1))
prep=lambda x:(x.to(dv,non_blocking=True).float()-128)/64
def fit(tr,ep=7):
    m=net().to(dv);o=torch.optim.AdamW(m.parameters(),2e-3,weight_decay=1e-3);P=tr[Y[tr].numpy()==1];N=tr[Y[tr].numpy()==0]
    st=ep*len(P)//192;s=torch.optim.lr_scheduler.OneCycleLR(o,4e-3,total_steps=st+1)
    for k in range(st):
        i=np.r_[np.random.choice(P,192),np.random.choice(N,320)];x=prep(X[i]);y=Y[i].to(dv)
        if np.random.rand()<.5:x=x.flip(3)
        if np.random.rand()<.5:x=x.flip(2)
        if np.random.rand()<.3:x=x[:,[0,1,2,4,3]]
        n=len(x);x[:,:3]=x[:,:3]*(1+.25*torch.randn(n,1,1,1,device=dv))+.3*torch.randn(n,3,1,1,device=dv)
        l=nn.functional.binary_cross_entropy_with_logits(m(x)[:,0],y);o.zero_grad();l.backward();o.step();s.step()
    return m.eval()
def pred(m,x):
    with torch.no_grad():return torch.cat([m(prep(x[i:i+4096]))[:,0].cpu() for i in range(0,len(x),4096)]).numpy()
t0=time.time();clips=sorted(set(G));fold=[clips[::3],clips[1::3],clips[2::3]]
for f in fold:   # clip-held-out check
    te=np.isin(G,f);m=fit(np.nonzero(~te)[0],4);q=pred(m,X[torch.from_numpy(np.nonzero(te)[0])]);y=Y.numpy()[te]
    print('heldout',f,'recall@0 %.3f'%(q[y==1]>0).mean(),'fpr@0 %.4f'%(q[y==0]>0).mean(),flush=True)
m=fit(np.arange(len(Y)));torch.save(m.state_dict(),'ball_patch.pt')
for f in sorted(glob.glob('pat/*.npz')):
    z=np.load(f);np.save(f.replace('pat','pat').replace('.npz','_s.npy'),pred(m,torch.from_numpy(z['p'])))
print('t %.0f'%(time.time()-t0),dv)
