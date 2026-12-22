"""Build a compact training cache for PawCut (cut-out + head box + species + is-there-a-pet).
Oxford-IIIT Pet (trimaps, head boxes, CC BY-SA 4.0) + COCO 2017 cats/dogs and pet-free scenes (annotations CC BY 4.0)."""
import os; ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import json, os, zipfile, subprocess, numpy as np, cv2, glob, xml.etree.ElementTree as ET, concurrent.futures as cf, random
from collections import defaultdict
B=ROOT+'/data'; S=320
random.seed(7); np.random.seed(7); cv2.setNumThreads(1)
# ---- COCO annotations
z=f'{B}/coco/ann.zip'
if not os.path.exists(z): subprocess.run(['curl','-s','-L','-o',z,'https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2017.zip'],check=True)
def load(split):
    with zipfile.ZipFile(z) as f: d=json.load(f.open(f'annotations/instances_{split}2017.json'))
    im={i['id']:i for i in d['images']}; by=defaultdict(list)
    for a in d['annotations']: by[a['image_id']].append(a)
    return im,by
def pick(split,npos,nneg):
    im,by=load(split); pos=[];neg=[]
    for i,info in im.items():
        A=by.get(i,[]); pets=[a for a in A if a['category_id'] in (17,18)]
        area=info['width']*info['height']
        if pets:
            if any(a['iscrowd'] for a in pets): continue
            m=max(pets,key=lambda a:a['area'])
            if m['area']/area<.04: continue
            pos.append((i,m['category_id'],pets))
        elif A: neg.append((i,0,[]))
    random.shuffle(pos); random.shuffle(neg)
    cats=[p for p in pos if p[1]==17]; dogs=[p for p in pos if p[1]==18]
    pos=cats[:npos//2]+dogs[:npos//2] if npos else pos
    return [(split,im[i],c,[a['segmentation'] for a in p]) for i,c,p in pos+neg[:nneg]]
jobs=pick('train',5600,1400)+pick('val',0,500)
os.makedirs(f'{B}/coco/img',exist_ok=True)
def fetch(j):
    s,info,_,_=j; fn=f"{B}/coco/img/{info['file_name']}"
    if os.path.exists(fn) and os.path.getsize(fn)>1000: return 1
    for _ in range(3):
        r=subprocess.run(['curl','-s','-f','--max-time','40','-o',fn,f"http://images.cocodataset.org/{s}2017/{info['file_name']}"])
        if r.returncode==0: return 1
    return 0
with cf.ThreadPoolExecutor(8) as ex: ok=list(ex.map(fetch,jobs))
print('coco',len(jobs),'ok',sum(ok),flush=True)
jobs=[j for j,o in zip(jobs,ok) if o]
# ---- Oxford
O=f'{B}/oxford'; items=[]
for sp in ('trainval','test'):
    for l in open(f'{O}/annotations/{sp}.txt'):
        n,c,s,b=l.split(); items.append((sp,n,int(s)))
def letter(im,interp):
    h,w=im.shape[:2]; r=S/max(h,w); nh,nw=max(1,round(h*r)),max(1,round(w*r)); im=cv2.resize(im,(nw,nh),interpolation=interp); t,l=(S-nh)//2,(S-nw)//2
    return im,t,l,nh,nw,r
rows=[]; N=len(items)+len(jobs)
X=np.lib.format.open_memmap(f'{B}/x.npy','w+',np.uint8,(N,S,S,3)); M=np.lib.format.open_memmap(f'{B}/m.npy','w+',np.uint8,(N,S,S)); H=np.lib.format.open_memmap(f'{B}/h.npy','w+',np.float32,(N,4))
k=0
for sp,n,s in items:
    im=cv2.imread(f'{O}/images/{n}.jpg'); tm=cv2.imread(f'{O}/annotations/trimaps/{n}.png',0)
    if im is None or tm is None: continue
    im=im[:,:,::-1]; a,t,l,nh,nw,r=letter(im,cv2.INTER_AREA); X[k]=0; X[k,t:t+nh,l:l+nw]=a
    m=np.where(tm==1,1,np.where(tm==3,2,0)).astype(np.uint8); a=letter(m,cv2.INTER_NEAREST)[0]; M[k]=0; M[k,t:t+nh,l:l+nw]=a
    H[k]=-1; f=f'{O}/annotations/xmls/{n}.xml'
    if os.path.exists(f):
        b=ET.parse(f).getroot().find('.//bndbox'); v=[float(b.find(q).text) for q in('xmin','ymin','xmax','ymax')]; H[k]=[v[0]*r+l,v[1]*r+t,v[2]*r+l,v[3]*r+t]
    rows.append(dict(src='oxford',split=sp,name=n,species=s,pet=1)); k+=1
for s,info,c,segs in jobs:
    im=cv2.imread(f"{B}/coco/img/{info['file_name']}")
    if im is None: continue
    im=im[:,:,::-1]; a,t,l,nh,nw,r=letter(im,cv2.INTER_AREA); X[k]=0; X[k,t:t+nh,l:l+nw]=a
    m=np.zeros(im.shape[:2],np.uint8)
    for sg in segs:
        for p in sg: cv2.fillPoly(m,[np.array(p,np.float32).reshape(-1,2).round().astype(np.int32)],1)
    a=letter(m,cv2.INTER_NEAREST)[0]; M[k]=0; M[k,t:t+nh,l:l+nw]=a; H[k]=-1
    rows.append(dict(src='coco',split=s,name=info['file_name'],species={17:1,18:2,0:0}[c],pet=int(c!=0))); k+=1
X.flush();M.flush();H.flush(); json.dump(rows,open(f'{B}/rows.json','w')); print('cached',k,'of',N)
import collections; print(collections.Counter((r['src'],r['split'],r['species']) for r in rows))
