"""How likely is a listed animal to still be waiting after 100 days? Public petfinder-mini sample (TensorFlow, 11,537 listings). The full competition data replaces it in the notebook."""
import os; ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import pandas as pd,numpy as np,json,lightgbm as lgb,warnings; warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedKFold; from sklearn.linear_model import LogisticRegression; from sklearn.metrics import roc_auc_score,brier_score_loss,average_precision_score; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
d=pd.read_csv(ROOT+'/data/petfinder-mini/petfinder-mini.csv'); d['y']=(d.AdoptionSpeed==4).astype(int)
def feats(d):
    x=pd.DataFrame(index=d.index); x['dog']=(d.Type=='Dog').astype(int); x['age']=np.log1p(d.Age.clip(upper=180)); x['baby']=(d.Age<=3).astype(int); x['female']=(d.Gender=='Female').astype(int)
    x['size']=d.MaturitySize.map({'Small':1,'Medium':2,'Large':3}).fillna(2); x['fur']=d.FurLength.map({'Short':1,'Medium':2,'Long':3}).fillna(1)
    for c in ('Vaccinated','Sterilized'): x[c.lower()]=d[c].map({'Yes':1,'No':-1}).fillna(0)
    x['injured']=(d.Health!='Healthy').astype(int); x['fee']=np.log1p(d.Fee); x['mixed']=d.Breed1.fillna('').str.contains('Mixed|Domestic|Tabby|Calico|Tuxedo',regex=True).astype(int); x['photos']=np.log1p(d.PhotoAmt); x['words']=np.log1p(d.Description.fillna('').str.split().str.len()); return x
X=feats(d); y=d.y.values; P={k:np.zeros(len(d)) for k in('rate','logit','lgb')}; mono=[0]*X.shape[1]
for tr,te in StratifiedKFold(5,shuffle=True,random_state=5).split(X,y):
    P['rate'][te]=y[tr].mean(); m=make_pipeline(StandardScaler(),LogisticRegression(C=.5,max_iter=500)).fit(X.iloc[tr],y[tr]); P['logit'][te]=m.predict_proba(X.iloc[te])[:,1]
    g=lgb.LGBMClassifier(n_estimators=260,learning_rate=.035,num_leaves=15,min_child_samples=60,subsample=.8,subsample_freq=1,colsample_bytree=.8,reg_lambda=5,verbose=-1,n_jobs=1).fit(X.iloc[tr],y[tr]); P['lgb'][te]=g.predict_proba(X.iloc[te])[:,1]
R={'n':len(d),'base_rate':round(float(y.mean()),4)}
for k,p in P.items(): R[k]=dict(auc=round(roc_auc_score(y,p),4),ap=round(average_precision_score(y,p),4),brier=round(brier_score_loss(y,p),4))
q=pd.qcut(P['lgb'],10,labels=False,duplicates='drop'); R['calibration']=[[round(float(P['lgb'][q==i].mean()),3),round(float(y[q==i].mean()),3)] for i in range(q.max()+1)]
g=lgb.LGBMClassifier(n_estimators=260,learning_rate=.035,num_leaves=15,min_child_samples=60,subsample=.8,subsample_freq=1,colsample_bytree=.8,reg_lambda=5,verbose=-1,n_jobs=1).fit(X,y); R['gain']=dict(sorted(zip(X.columns,(g.booster_.feature_importance('gain')/g.booster_.feature_importance('gain').sum()).round(3).tolist()),key=lambda t:-t[1]))
json.dump(R,open(ROOT+'/ml/out/wait_model.json','w'),indent=1); print(json.dumps({k:v for k,v in R.items()}))
import re,subprocess
A=json.loads(subprocess.run(['node','-e',"import('"+ROOT+"/app/src/seed.js').then(s=>console.log(JSON.stringify(s.DEMO)))"],capture_output=True,text=True).stdout); W={}
for id,name,sp,mo,sex,line,need,r,got in A:
    row=pd.DataFrame([dict(Type=sp.title(),Age=mo,Breed1='Mixed Breed' if sp=='dog' else 'Domestic Short Hair',Gender=sex.title(),MaturitySize='Medium',FurLength='Short',Vaccinated='No' if need in('jab','both') else 'Yes',Sterilized='No' if need in('neuter','both') else 'Yes',Health='Minor Injury' if ('Three legs' in line or 'Diabetic' in line) else 'Healthy',Fee=0,Description=line,PhotoAmt=2)]); W[id]=round(float(g.predict_proba(feats(row))[0,1]),3)
json.dump(W,open(ROOT+'/ml/out/demo_wait.json','w')); print(W)
