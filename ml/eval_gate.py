"""How often would a dog slip onto a Raya packet, and how often would a cat be refused, at different cut-offs?"""
import os,json,sys,numpy as np,cv2,torch; ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0,ROOT+'/ml'); from pawcut_model import PawCut
B=ROOT+'/data'; rows=json.load(open(B+'/rows.json')); X=np.load(B+'/x.npy',mmap_mode='r'); net=PawCut(False); net.load_state_dict(torch.load(ROOT+'/ml/out/pawcut.pt')); net.eval(); torch.set_num_threads(2)
MEAN=np.array([.485,.456,.406],np.float32); STD=np.array([.229,.224,.225],np.float32); idx=[i for i,r in enumerate(rows) if r['split'] in('test','val') and r['species'] in(1,2) and not(r['src']=='coco' and not r['pet'])]; g=[]
with torch.no_grad():
    for k in range(0,len(idx),32): g.append(torch.sigmoid(net(torch.from_numpy(np.stack([((cv2.resize(np.asarray(X[i]),(256,256),interpolation=cv2.INTER_AREA).astype(np.float32)/255-MEAN)/STD).transpose(2,0,1) for i in idx[k:k+32]])))[1]).numpy())
g=np.concatenate(g); sp=np.array([rows[i]['species'] for i in idx]); src=np.array([rows[i]['src'] for i in idx]); R={}
for s in ('oxford','coco'):
    m=src==s; R[s]=dict(cats=int((m&(sp==1)).sum()),dogs=int((m&(sp==2)).sum()),**{f'cutoff {t}':dict(dogs_let_through=round(float((g[m&(sp==2),1]<=t).mean()),4),cats_refused=round(float((g[m&(sp==1),1]>t).mean()),4)) for t in (.5,.3,.2,.1)})
json.dump(R,open(ROOT+'/ml/out/gate_eval.json','w'),indent=1); print(json.dumps(R,indent=1))
