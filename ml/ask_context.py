"""Does distance between the ask and what people had in mind matter? Context-level test (6 page types x 3 asks)."""
import os; ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd, json
from scipy.optimize import minimize
d=pd.read_csv(ROOT+'/data/dv/defaults_donations.tab',sep='\t',usecols=['default_donation','receiver_type','tax_deductible','donate','donated_amount'])
d.columns=['ask','kind','tax','gave','gift']; d['ctx']=d.kind+'|'+d.tax.astype(int).astype(str)
GRID=np.array([1,2,3,5,7.5,10,12.5,15,20,25,30,35,40,50,60,75,100,125,150,200,250,300,500,1000,2500.]); lg=np.log(GRID)
edges=np.concatenate([[0],np.sqrt(GRID[1:]*GRID[:-1]),[1e9]]); tb=lambda x:np.clip(np.digitize(x,edges)-1,0,len(GRID)-1)
don=d[d.gave==1]; C=sorted(d.ctx.unique()); A=[0,10,20,50]
cnt={(c,a):np.bincount(tb(don[(don.ctx==c)&(don.ask==a)].gift.values),minlength=len(GRID)).astype(float) for c in C for a in A}
vis={(c,a):int(((d.ctx==c)&(d.ask==a)).sum()) for c in C for a in A}
glob=sum(cnt[c,0] for c in C); glob=glob/glob.sum()
P0={c:(cnt[c,0]+30*glob)/(cnt[c,0].sum()+30) for c in C}; R0={c:cnt[c,0].sum()/vis[c,0] for c in C}
print({c:(round(float(GRID[np.searchsorted(np.cumsum(P0[c]),.5)]),1),round(R0[c],4),int(cnt[c,0].sum())) for c in C})
def pred(c,a,th,kind):
    p0=P0[c]; ib=int(tb(np.array([a]))[0]); dist=np.log(a)-lg
    if kind=='ignore': return p0*R0[c]
    if kind=='flat': lam=th[0]; q=p0*(1-lam); q[ib]+=lam; return q*R0[c]*(1-th[1])
    al,be,ga=th[:3]; drop=np.clip(ga*np.maximum(dist,0),0,.9)*p0; stay=p0-drop; mv=stay*al*np.exp(-be*np.abs(dist)); q=stay-mv; q[ib]+=mv.sum(); return q*R0[c]
def nll(th,cells,kind):
    if kind!='ignore' and ((np.array(th)<0).any() or th[0]>.95 or (kind=='flat' and th[1]>.9)): return 1e12
    L=0
    for c,a in cells:
        q=np.clip(pred(c,a,th,kind),1e-9,None); L-=(cnt[c,a]*np.log(q)).sum()+(vis[c,a]-cnt[c,a].sum())*np.log(1-q.sum())
    return L
def fit(cells,kind):
    if kind=='ignore': return []
    x0=[.15,.02] if kind=='flat' else [.2,.6,.03]
    return minimize(nll,x0,args=(cells,kind),method='Nelder-Mead',options=dict(maxiter=4000,xatol=1e-5,fatol=1e-3)).x
cells=[(c,a) for c in C for a in (10,20,50)]; out={}
for name,groups in (('leave_one_ask_out',[[x for x in cells if x[1]==a] for a in (10,20,50)]),('leave_one_page_type_out',[[x for x in cells if x[0]==c] for c in C]),('leave_one_cell_out',[[x] for x in cells])):
    tot={k:0 for k in('ignore','flat','distance')}; per=[]
    for g in groups:
        tr=[x for x in cells if x not in g]; r={}
        for k in tot: v=nll(fit(tr,k),g,k); tot[k]+=v; r[k]=round(v,1)
        per.append((str(g[0] if len(g)==1 else (g[0][1] if name=='leave_one_ask_out' else g[0][0])),r))
    base=tot['ignore']; out[name]={k:round(base-v,1) for k,v in tot.items()}; print(name,'held-out log-likelihood gain over ignoring the ask:',out[name]); 
    if name!='leave_one_cell_out': print('   ',per)
th=fit(cells,'distance'); fl=fit(cells,'flat'); print('distance params (pull, decay, dropout)',th.round(4),'flat',fl.round(4))
# bootstrap the leave-one-cell-out advantage of distance over flat
rng=np.random.default_rng(1); 
loc=[]
for x in cells:
    tr=[y for y in cells if y!=x]; loc.append((nll(fit(tr,'flat'),[x],'flat')-nll(fit(tr,'distance'),[x],'distance')))
loc=np.array(loc); print('cells where distance beats flat:',(loc>0).sum(),'of',len(loc),'sum',loc.sum().round(1),'cells',dict(zip([f'{c}@{a}' for c,a in cells],loc.round(1))))
bs=[rng.choice(loc,len(loc)).sum() for _ in range(5000)]; print('95% interval of total gain',np.percentile(bs,[2.5,97.5]).round(1))
json.dump(dict(gain=out,params=dict(pull=float(th[0]),decay=float(th[1]),dropout=float(th[2])),flat=dict(pull=float(fl[0]),dropout=float(fl[1])),cells_won=int((loc>0).sum()),cells=len(loc),adv=float(loc.sum()),adv_ci=np.percentile(bs,[2.5,97.5]).round(1).tolist()),open(ROOT+'/ml/out/ask_context.json','w'),indent=1)
