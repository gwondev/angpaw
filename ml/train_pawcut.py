import os; ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import json,numpy as np,cv2,torch,time,sys,os,math,copy
import torch.nn.functional as F
from torch.utils.data import Dataset,DataLoader
sys.path.insert(0,os.path.dirname(__file__)); from pawcut_model import PawCut
B=ROOT+'/data'; OUT=ROOT+'/ml/out'; os.makedirs(OUT,exist_ok=True)
EP=int(os.environ.get('EP',9)); BS=int(os.environ.get("BS",24)); SZ=int(os.environ.get("SZ",256)); SEED=11
torch.manual_seed(SEED); np.random.seed(SEED); torch.set_num_threads(2); cv2.setNumThreads(0)
rows=json.load(open(f'{B}/rows.json')); X=np.load(f'{B}/x.npy',mmap_mode='r'); M=np.load(f'{B}/m.npy',mmap_mode='r'); H=np.load(f'{B}/h.npy',mmap_mode='r')
rng=np.random.default_rng(SEED)
ox=[i for i,r in enumerate(rows) if r['src']=='oxford' and r['split']=='trainval']; rng.shuffle(ox); hold=set(ox[:560])      # 560 trainval photos kept aside: model selection + head-box test
tr=[i for i in ox if i not in hold]+[i for i,r in enumerate(rows) if r['src']=='coco' and r['split']=='train']
json.dump(sorted(int(i) for i in hold),open(f'{OUT}/holdout_idx.json','w'))
MEAN=np.array([.485,.456,.406],np.float32)*255; STD=np.array([.229,.224,.225],np.float32)*255
class DS(Dataset):
    def __init__(s,idx,aug): s.idx=idx; s.aug=aug
    def __len__(s): return len(s.idx)
    def __getitem__(s,k):
        i=s.idx[k]; im=np.asarray(X[i]); m=np.asarray(M[i]); h=np.asarray(H[i]); r=np.random.default_rng(torch.randint(0,2**31,(1,)).item()) if s.aug else None
        hm=np.zeros(m.shape,np.uint8); 
        if h[0]>=0: cv2.rectangle(hm,(int(h[0]),int(h[1])),(int(h[2]),int(h[3])),1,-1)
        S=im.shape[0]
        if s.aug:
            sc=SZ/S*math.exp(r.uniform(math.log(.72),math.log(1.7))); ang=r.normal(0,9); fl=r.random()<.5
            A=cv2.getRotationMatrix2D((S/2,S/2),ang,sc); j=.5*max(0,sc*S-SZ)+18; A[0,2]+=SZ/2-S/2+r.uniform(-j,j); A[1,2]+=SZ/2-S/2+r.uniform(-j,j)
            if fl: A=np.array([[-1,0,SZ-1],[0,1,0]],float)@np.vstack([A,[0,0,1]])
            bv=tuple(int(v) for v in r.integers(0,256,3))
        else: A=np.array([[SZ/S,0,0],[0,SZ/S,0]],float); bv=(0,0,0)
        im=cv2.warpAffine(im,A,(SZ,SZ),flags=cv2.INTER_LINEAR,borderValue=bv); m=cv2.warpAffine(m,A,(SZ,SZ),flags=cv2.INTER_NEAREST); hm=cv2.warpAffine(hm,A,(SZ,SZ),flags=cv2.INTER_NEAREST)
        x=im.astype(np.float32)
        if s.aug:
            x=x*r.uniform(.55,1.4)+r.uniform(-22,22); g=x.mean(2,keepdims=True); x=g+(x-g)*r.uniform(.3,1.5); x=(x-128)*r.uniform(.7,1.3)+128; x*=r.uniform(.88,1.12,3).astype(np.float32)
            if r.random()<.15: x=cv2.GaussianBlur(x,(0,0),r.uniform(.5,1.8))
            if r.random()<.2: x+=r.normal(0,r.uniform(2,14),x.shape).astype(np.float32)
            x=np.clip(x,0,255)
        x=(x-MEAN)/STD; q=rows[i]
        y=(m==1).astype(np.float32); w=np.where(m==2,.0,1.).astype(np.float32); vis=y.sum()
        return torch.from_numpy(x.transpose(2,0,1).copy()),torch.from_numpy(y),torch.from_numpy(w),torch.from_numpy(hm.astype(np.float32)),torch.tensor([float(h[0]>=0),float(q['pet'] and (vis>150)),float(q['species']==2),float(q['pet'] and not vis>150)])
def dice(p,y,w): p=p*w;y=y*w; return 1-(2*(p*y).sum((1,2))+1)/((p+y).sum((1,2))+1)
def loss_fn(m,g,y,w,h,t):
    m=F.interpolate(m,size=y.shape[-2:],mode='bilinear',align_corners=False); a,b=m[:,0],m[:,1]; hh,pet,dog,skip=t[:,0],t[:,1],t[:,2],t[:,3]
    bce=(F.binary_cross_entropy_with_logits(a,y,reduction='none')*w).mean((1,2)); l=(bce+dice(a.sigmoid(),y,w)*pet).mean()
    lh=((F.binary_cross_entropy_with_logits(b,h,reduction='none').mean((1,2))+dice(b.sigmoid(),h,torch.ones_like(h)))*hh).sum()/hh.sum().clamp(min=1)
    lp=(F.binary_cross_entropy_with_logits(g[:,0],pet,reduction='none')*(1-skip)).mean(); ld=(F.binary_cross_entropy_with_logits(g[:,1],dog,reduction='none')*pet).sum()/pet.sum().clamp(min=1)
    return l+.6*lh+.35*lp+.35*ld,(l.item(),lh.item(),lp.item(),ld.item())
@torch.no_grad()
def evaluate(net,idx):
    net.eval(); I=[];P=[];D=[]
    for x,y,w,h,t in DataLoader(DS(idx,False),32):
        m,g=net(x.to(memory_format=torch.channels_last)); m=F.interpolate(m,size=y.shape[-2:],mode='bilinear',align_corners=False)[:,0]>0
        yb=y>0; wb=w>0; I+=((m&yb&wb).sum((1,2))/((m|yb)&wb).sum((1,2)).clamp(min=1)).tolist(); P+=(g[:,0]>0).float().tolist(); D+=((g[:,1]>0).float()==t[:,2]).float().tolist()
    return np.mean(I),np.mean(P),np.mean(D)
if __name__=='__main__':
    net=PawCut().to(memory_format=torch.channels_last); enc=[p for n,p in net.named_parameters() if n.startswith('s')]; dec=[p for n,p in net.named_parameters() if not n.startswith('s')]
    opt=torch.optim.AdamW([dict(params=enc,lr=2.5e-4),dict(params=dec,lr=1.6e-3)],weight_decay=1e-2); dl=DataLoader(DS(tr,True),BS,shuffle=True,num_workers=1,drop_last=True,persistent_workers=True,prefetch_factor=4)
    steps=EP*len(dl); sch=torch.optim.lr_scheduler.OneCycleLR(opt,[2.5e-4,1.6e-3],total_steps=steps,pct_start=.08,div_factor=20,final_div_factor=200)
    ema=copy.deepcopy(net); bf=os.environ.get('BF16','1')=='1'; k=0; best=0; t0=time.time(); hv=sorted(hold)[:280]
    print('train',len(tr),'steps',steps,flush=True)
    for ep in range(EP):
        net.train(); ag=np.zeros(4)
        for it,(x,y,w,h,t) in enumerate(dl):
            x=x.to(memory_format=torch.channels_last)
            with torch.autocast('cpu',torch.bfloat16,enabled=bf): m,g=net(x)
            l,parts=loss_fn(m.float(),g.float(),y,w,h,t); opt.zero_grad(set_to_none=True); l.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(),2.); opt.step(); sch.step(); k+=1
            dcy=min(.998,(1+k)/(10+k))
            with torch.no_grad():
                for a,b in zip(ema.state_dict().values(),net.state_dict().values()):
                    if a.dtype.is_floating_point: a.mul_(dcy).add_(b,alpha=1-dcy)
                    else: a.copy_(b)
            ag+=parts
            if k in (20,100) or k%200==0: print(f'step {k} {time.time()-t0:.0f}s loss {ag/(it+1)}',flush=True)
        r=evaluate(ema,hv); print(f'epoch {ep+1} IoU {r[0]:.4f} pet {r[1]:.3f} dog/cat {r[2]:.4f} {time.time()-t0:.0f}s',flush=True)
        torch.save(ema.state_dict(),f'{OUT}/pawcut_last.pt')
        if r[0]>best: best=r[0]; torch.save(ema.state_dict(),f'{OUT}/pawcut.pt')
