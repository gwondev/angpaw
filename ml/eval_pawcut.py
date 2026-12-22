"""Held-out evaluation of PawCut against simple and off-the-shelf alternatives, with error analysis."""
import os; ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import json,sys,os,numpy as np,cv2,torch,time,collections; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import torch.nn.functional as F,torchvision; from pawcut_model import PawCut; from sklearn.metrics import roc_auc_score
B=ROOT+'/data'; OUT=ROOT+'/ml/out'; torch.set_num_threads(2); rng=np.random.default_rng(1)
rows=json.load(open(f'{B}/rows.json')); X=np.load(f'{B}/x.npy',mmap_mode='r'); M=np.load(f'{B}/m.npy',mmap_mode='r'); H=np.load(f'{B}/h.npy',mmap_mode='r'); hold=json.load(open(f'{OUT}/holdout_idx.json'))
net=PawCut(False); net.load_state_dict(torch.load(sys.argv[1] if len(sys.argv)>1 else f'{OUT}/pawcut.pt')); net.eval()
MEAN=np.array([.485,.456,.406],np.float32); STD=np.array([.229,.224,.225],np.float32)
def pre(i): im=cv2.resize(np.asarray(X[i]),(256,256),interpolation=cv2.INTER_AREA); return im,((im.astype(np.float32)/255-MEAN)/STD).transpose(2,0,1)
def gt(i): return cv2.resize(np.asarray(M[i]),(256,256),interpolation=cv2.INTER_NEAREST)
def iou(p,m): v=m!=2; p=p&v; g=(m==1); return (p&g).sum()/max(1,((p|g)&v).sum())
def biou(p,m,d=5): # overlap only inside a thin band around the true edge
    g=(m==1).astype(np.uint8); k=np.ones((2*d+1,2*d+1),np.uint8); band=(cv2.dilate(g,k)-cv2.erode(g,k))>0; band&=(m!=2); return (p&(g>0)&band).sum()/max(1,((p|(g>0))&band).sum())
@torch.no_grad()
def run(idx,bs=32):
    ms=[];hs=[];g=[]
    for k in range(0,len(idx),bs):
        x=torch.from_numpy(np.stack([pre(i)[1] for i in idx[k:k+bs]])); m,c=net(x); m=F.interpolate(m,size=(256,256),mode='bilinear',align_corners=False).numpy(); ms+=list(m[:,0]>0); hs+=list(m[:,1]); g+=list(torch.sigmoid(c).numpy())
    return ms,hs,np.array(g)
ot=[i for i,r in enumerate(rows) if r['src']=='oxford' and r['split']=='test']; rng.shuffle(ot); ot=ot[:1200]
cp=[i for i,r in enumerate(rows) if r['src']=='coco' and r['split']=='val' and r['pet']]; cn=[i for i,r in enumerate(rows) if r['src']=='coco' and r['split']=='val' and not r['pet']]
R={'n':dict(oxford_test=len(ot),coco_pets=len(cp),coco_no_pet=len(cn))}; P={}
for nm,idx in (('oxford',ot),('coco',cp)): P[nm]=run(idx)
yy,xx=np.mgrid[0:256,0:256]; ell=((xx-128)/92)**2+((yy-128)/104)**2<1
lr=torchvision.models.segmentation.lraspp_mobilenet_v3_large(weights='COCO_WITH_VOC_LABELS_V1').eval()
import onnxruntime as ort; _o=ort.SessionOptions(); _o.intra_op_num_threads=2; U=ort.InferenceSession(B+'/u2netp.onnx',_o)   # github.com/danielgatis/rembg releases, v0.0.0
def u2(im): x=im.astype(np.float32)/max(1,im.max()); o=U.run(None,{U.get_inputs()[0].name:((x-MEAN)/STD).transpose(2,0,1)[None].astype(np.float32)})[0][0,0]; o=(o-o.min())/(o.max()-o.min()+1e-8); return cv2.resize(o,(256,256),interpolation=cv2.INTER_LINEAR)>.5
def grab(im):
    m=np.zeros((256,256),np.uint8); b=np.zeros((1,65)); f=np.zeros((1,65)); valid=np.where(im.max((1,2))>0)[0]; vx=np.where(im.max((0,2))>0)[0]
    if len(valid)<20: return ell
    t,bm,l,r=valid[0],valid[-1],vx[0],vx[-1]; h,w=bm-t,r-l
    try: cv2.grabCut(im,m,(int(l+.08*w),int(t+.08*h),int(.84*w),int(.84*h)),b,f,3,cv2.GC_INIT_WITH_RECT)
    except cv2.error: return ell
    return (m==1)|(m==3)
S={}
for nm,idx in (('oxford',ot),('coco',cp)):
    sub=idx[:400]; T=[gt(i) for i in idx]; mine=[iou(p,m) for p,m in zip(P[nm][0],T)]; mb=[biou(p,m) for p,m in zip(P[nm][0],T)]
    base={'ellipse':[iou(ell,m) for m in T],'grabcut':[iou(grab(pre(i)[0][:,:,::-1].copy()),m) for i,m in zip(sub,T)]}; q=[]
    with torch.no_grad():
        for k in range(0,len(sub),16): o=lr(torch.from_numpy(np.stack([pre(i)[1] for i in sub[k:k+16]])))['out'].argmax(1).numpy(); q+=[((a==8)|(a==12)) for a in o]
    base['voc_mobilenet']=[iou(p,m) for p,m in zip(q,T)]
    base['u2netp']=[iou(u2(np.asarray(X[i])),m) for i,m in zip(sub,T)]
    S[nm]={'pawcut':dict(iou=round(float(np.mean(mine)),4),median=round(float(np.median(mine)),4),edge=round(float(np.mean(mb)),4),good=round(float(np.mean(np.array(mine)>.85)),4),bad=round(float(np.mean(np.array(mine)<.6)),4))}|{k:dict(iou=round(float(np.mean(v)),4)) for k,v in base.items()}|{'pawcut_same_400':round(float(np.mean(mine[:400])),4)}
    # error analysis
    e=[]; 
    for i,v,m in zip(idx,mine,T):
        im=pre(i)[0]; g=m==1; lum=im[g].mean() if g.any() else 0; bg=im[(m==0)&(im.max(2)>0)]; e.append((v,g.mean(),lum,abs(lum-(bg.mean() if len(bg) else 0)),rows[i]['species']))
    e=np.array(e); q=lambda c:dict(n=int(c.sum()),iou=round(float(e[c,0].mean()),4) if c.sum() else None)
    S[nm]['slices']={'dark pet (mean brightness < 60)':q(e[:,2]<60),'low contrast with background (< 15)':q(e[:,3]<15),'small in frame (< 12%)':q(e[:,1]<.12),'cat':q(e[:,4]==1),'dog':q(e[:,4]==2)}
R['cutout']=S
# head box, species, is-there-a-pet
def hbox(h):
    b=(h>0).astype(np.uint8); n,l,st,_=cv2.connectedComponentsWithStats(b); 
    if n<2: return None
    k=1+np.argmax(st[1:,4]); return st[k,0],st[k,1],st[k,0]+st[k,2],st[k,1]+st[k,3]
def bi(a,b): x0,y0,x1,y1=max(a[0],b[0]),max(a[1],b[1]),min(a[2],b[2]),min(a[3],b[3]); I=max(0,x1-x0)*max(0,y1-y0); return I/((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-I)
hh=[i for i in hold if H[i][0]>=0][280:]; hh=hh if len(hh)>150 else [i for i in hold if H[i][0]>=0]; ms,hs,g=run(hh); v=[];bv=[]
for i,m,h in zip(hh,ms,hs):
    t=np.asarray(H[i])*256/320; p=hbox(h); v.append(bi(p,t) if p else 0); ys,xs=np.where(m); 
    if len(ys): y0,y1,x0,x1=ys.min(),ys.max(),xs.min(),xs.max(); s=.45*min(y1-y0,x1-x0)+10; cx=xs[ys<y0+.35*(y1-y0)].mean() if (ys<y0+.35*(y1-y0)).any() else (x0+x1)/2; bv.append(bi((cx-s/2,y0,cx+s/2,y0+s),t))
    else: bv.append(0)
v,bv=np.array(v),np.array(bv); R['head']=dict(n=len(v),mean_iou=round(float(v.mean()),4),hit50=round(float((v>.5).mean()),4),rule_mean_iou=round(float(bv.mean()),4),rule_hit50=round(float((bv>.5).mean()),4))
R['species']={nm:round(float(np.mean((P[nm][2][:,1]>.5)==np.array([rows[i]['species']==2 for i in idx]))),4) for nm,idx in(('oxford',ot),('coco',cp))}
gn=run(cn)[2][:,0]; gp=np.concatenate([P['coco'][2][:,0]]); R['is_pet']=dict(auc=round(float(roc_auc_score(np.r_[np.ones(len(gp)),np.zeros(len(gn))],np.r_[gp,gn])),4),pets_accepted=round(float((gp>.5).mean()),4),no_pet_rejected=round(float((gn<.5).mean()),4),wrong=dict(collections.Counter()))
json.dump(R,open(f'{OUT}/pawcut_eval.json','w'),indent=1); print(json.dumps(R,indent=1))
# worst cases sheet
w=np.argsort([iou(p,gt(i)) for p,i in zip(P['coco'][0],cp)])[:10]; t=[]
for k in w: im=pre(cp[k])[0].copy(); m=P['coco'][0][k]; im[~m]=(im[~m]*.3).astype(np.uint8); t.append(np.vstack([pre(cp[k])[0],im]))
cv2.imwrite('/tmp/worst.jpg',np.hstack(t)[:,:,::-1])
