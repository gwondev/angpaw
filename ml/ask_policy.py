"""Ask & tip policy, learned and tested on a randomized online-giving experiment.

Data: Altmann, Falk, Heidhues, Jayaraman & Teirlinck (2019), "Defaults and Donations",
Review of Economics and Statistics. 684,048 donation-page visits, 12 randomized arms.
Harvard Dataverse doi:10.7910/DVN/DHKQ7B, CC0 1.0.
"""
import os; ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import json, sys, numpy as np, pandas as pd
from scipy.optimize import minimize
SRC = sys.argv[1] if len(sys.argv) > 1 else ROOT+'/data/dv/defaults_donations.tab'
OUT = sys.argv[2] if len(sys.argv) > 2 else ROOT+'/ml/out'
import os; os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20261222)
d = pd.read_csv(SRC, sep='\t', usecols=['default_donation','default_codonation','receiver_type','tax_deductible','donate','donated_amount','codonated_amount','codonated_pct'])
d.columns = ['ask','tip','kind','tax','gave','gift','tipamt','tippct']
CAP = float(d.gift.quantile(.998))
d['gift_w'] = d.gift.clip(upper=CAP)
TCAP = float(d.loc[d.tipamt>0,'tipamt'].quantile(.99)); d['tip_w'] = d.tipamt.clip(upper=TCAP)
R = {'n_visits': int(len(d)), 'n_donors': int(d.gave.sum()), 'gift_cap_eur': CAP, 'tip_cap_eur': round(TCAP,2)}

def boot_ratio(a, b, B=2000):
    """relative difference of means a vs b, normal approx on log scale via delta method"""
    ma, mb = a.mean(), b.mean(); va, vb = a.var(ddof=1)/len(a), b.var(ddof=1)/len(b)
    r = ma/mb - 1; se = np.sqrt(va/mb**2 + ma**2*vb/mb**4)
    return dict(rel=round(r,4), lo=round(r-1.96*se,4), hi=round(r+1.96*se,4), base=round(mb*1000,1), new=round(ma*1000,1))

# ---------- 1. main effects ----------
R['tip'] = {f'{x}_vs_{y}': {m: boot_ratio(d.loc[d.tip==x,c], d.loc[d.tip==y,c]) for m,c in
            (('donors','gave'),('to_animals','gift_w'),('to_animals_raw','gift'),('to_platform','tip_w'),('to_platform_raw','tipamt'))}
            for x,y in ((10,5),(15,5),(15,10))}
R['ask'] = {f'{x}_vs_{y}': {m: boot_ratio(d.loc[d.ask==x,c], d.loc[d.ask==y,c]) for m,c in (('donors','gave'),('to_animals','gift_w'))}
            for x,y in ((10,0),(20,0),(50,0),(10,50),(20,50))}
don = d[d.gave==1]
R['tip_choice'] = {str(t): {k: round(float(v),4) for k,v in dict(zero=(g.tippct.round(2)==0).mean(), default=(g.tippct.round(2)==t).mean()).items()} for t,g in don.groupby('tip')}

# ---------- 2. off-policy value of policies, cross-fitted, known propensity 1/12 ----------
d['arm'] = d.ask.astype(str)+'/'+d.tip.astype(str); arms = sorted(d.arm.unique())
d['ctx'] = d.kind+'|'+d.tax.astype(int).astype(str); ctxs = sorted(d.ctx.unique())
prop = d.arm.value_counts(normalize=True).to_dict()
K = 10; d['fold'] = rng.integers(0, K, len(d))
def ips(sel, y, p):                       # self-normalised IPS: mean outcome among matched visits
    return y[sel]
pol_vals = {k: {'gift':[], 'tip':[], 'gave':[]} for k in ('A no default, 5% tip','B random arm','C best fixed arm','D best arm per context','E AngPaw rule')}
chosen = []
for f in range(K):
    tr, te = d[d.fold!=f], d[d.fold==f]
    tr = tr.assign(tot=tr.gift_w+tr.tip_w)
    best = tr.groupby('arm').tot.mean().idxmax()
    g = tr.groupby(['ctx','arm']).tot.agg(['mean','size','var']).reset_index()
    # shrink context-arm means to arm main effect (empirical Bayes) so noisy cells do not win by luck
    main = tr.groupby('arm').tot.mean(); cm = tr.groupby('ctx').tot.mean(); gm = tr.tot.mean()
    g['prior'] = g.arm.map(main)*g.ctx.map(cm)/gm; g['se2'] = g['var']/g['size']
    tau2 = max(1e-9, ((g['mean']-g.prior)**2 - g.se2).mean()); g['post'] = (g['mean']*tau2+g.prior*g.se2)/(tau2+g.se2)
    bc = g.loc[g.groupby('ctx').post.idxmax()].set_index('ctx').arm.to_dict(); chosen.append((best, bc))
    m = {'A no default, 5% tip': te.arm.eq('0/5'), 'B random arm': pd.Series(True,index=te.index), 'C best fixed arm': te.arm.eq(best),
         'D best arm per context': te.arm.eq(te.ctx.map(bc)), 'E AngPaw rule': te.ask.isin([10,20]) & te.tip.eq(15)}
    for k,s in m.items():
        for o,c in (('gift','gift_w'),('tip','tip_w'),('gave','gave')): pol_vals[k][o].append(te.loc[s,c].values)
R['policy'] = {}
for k,v in pol_vals.items():
    row = {}
    for o in v:
        x = np.concatenate(v[o]); row[o] = [round(x.mean()*1000,1), round(1.96*x.std(ddof=1)/np.sqrt(len(x))*1000,1)]
    row['n'] = int(len(x)); x = np.concatenate(v['gift'])+np.concatenate(v['tip']); row['total'] = [round(x.mean()*1000,1), round(1.96*x.std(ddof=1)/np.sqrt(len(x))*1000,1)]
    R['policy'][k] = row
R['policy_choice_fixed'] = pd.Series([c[0] for c in chosen]).value_counts().to_dict()

# ---------- 3. ask-response model + leave-one-ask-out ----------
# grid of gift sizes (focal points + bins) -> discrete distribution
GRID = np.array([1,2,3,5,7.5,10,12.5,15,20,25,30,35,40,50,60,75,100,125,150,200,250,300,500,1000,2500.])
edges = np.concatenate([[0],np.sqrt(GRID[1:]*GRID[:-1]),[1e9]])
def to_bin(x): return np.clip(np.digitize(x, edges)-1, 0, len(GRID)-1)
don = d[d.gave==1].copy(); don['b'] = to_bin(don.gift.values)
exact = lambda a: np.isclose(don.gift, a)
lg = np.log(GRID)
def predict(p0, ask, th):
    """p0: gift distribution with an empty box. Returns (distribution of gifts among visitors who would give, share who drop out)."""
    if ask == 0: return p0.copy(), 0.0
    a, bu, bd, gam = th
    dist = np.log(ask) - lg                               # >0: the ask is above what the donor had in mind
    pull = np.where(dist>=0, a*np.exp(-bu*np.abs(dist)), a*np.exp(-bd*np.abs(dist)))
    drop = np.clip(gam*np.maximum(dist,0), 0, .9)*p0      # people asked for more than they had in mind may leave
    stay = p0 - drop; move = stay*pull; out = stay-move
    out[to_bin(np.array([ask]))[0]] += move.sum()
    return out, drop.sum()
def nll(par, counts, visits, tr_asks):
    w = np.exp(par[:len(GRID)]-par[:len(GRID)].max()); p0 = w/w.sum(); r0 = 1/(1+np.exp(-par[len(GRID)]))
    t = par[len(GRID)+1:]; th = (1/(1+np.exp(-t[0])), np.exp(t[1]), np.exp(t[2]), np.exp(t[3]))
    L = 0
    for a in tr_asks:
        q,_ = predict(p0, a, th); q = np.clip(q*r0, 1e-12, None)
        L -= (counts[a]*np.log(q)).sum() + (visits[a]-counts[a].sum())*np.log(1-q.sum())
    return L + 1e-3*(par[:len(GRID)]**2).sum()
asks = [0,10,20,50]
counts = {a: np.bincount(don.loc[don.ask==a,'b'], minlength=len(GRID)).astype(float) for a in asks}
visits = {a: int((d.ask==a).sum()) for a in asks}
def fit(tr):
    x0 = np.concatenate([np.log(sum(counts[a] for a in tr)+1), [-3.35], [-1.5, 0, 0, -3]])
    r = minimize(nll, x0, args=(counts,visits,tr), method='L-BFGS-B', options=dict(maxiter=800,maxfun=200000))
    p = r.x; w = np.exp(p[:len(GRID)]-p[:len(GRID)].max()); t = p[len(GRID)+1:]
    return w/w.sum(), 1/(1+np.exp(-p[len(GRID)])), (1/(1+np.exp(-t[0])), np.exp(t[1]), np.exp(t[2]), np.exp(t[3]))
def score(q, r, a):
    pr = np.clip(q*r,1e-12,None); return -((counts[a]*np.log(pr)).sum()+(visits[a]-counts[a].sum())*np.log(1-pr.sum()))
loo = []
for held in (10,20,50):
    tr = [a for a in asks if a!=held]; p0,r0,th = fit(tr); q,drop = predict(p0, held, th)
    ib = to_bin(np.array([held]))[0]
    emp0 = counts[0]/counts[0].sum()
    # baselines: (i) ignore the ask; (ii) every ask moves the same fixed share, whatever the amount; (iii) all other arms pooled
    o = [a for a in tr if a!=0]
    lam = np.mean([max(0,(counts[a][to_bin(np.array([a]))[0]]/counts[a].sum()-emp0[to_bin(np.array([a]))[0]])/(1-emp0[to_bin(np.array([a]))[0]])) for a in o])
    fl = emp0*(1-lam); fl[ib]+=lam; rr = counts[0].sum()/visits[0]; rate_o = np.mean([counts[a].sum()/visits[a] for a in tr])
    eps = lambda x:(x+1e-6)/(x+1e-6).sum()
    obs = counts[held]/counts[held].sum()
    pred_mean = lambda q:(np.minimum(GRID,CAP)*q/q.sum()).sum()
    row = dict(held=held, at_ask_obs=round(obs[ib],4), at_ask_model=round((q/q.sum())[ib],4), at_ask_ignore=round(emp0[ib],4), at_ask_flat=round(fl[ib],4),
               donors_obs=round(1000*counts[held].sum()/visits[held],2), donors_model=round(1000*r0*q.sum(),2), donors_ignore=round(1000*rr,2),
               nll_model=round(score(q,r0,held),1), nll_ignore=round(score(eps(emp0),rr,held),1), nll_flat=round(score(eps(fl),rr,held),1),
               tv_model=round(.5*np.abs(q/q.sum()-obs).sum(),4), tv_ignore=round(.5*np.abs(emp0-obs).sum(),4), tv_flat=round(.5*np.abs(fl-obs).sum(),4),
               params=[round(float(x),3) for x in th])
    loo.append(row)
R['leave_one_ask_out'] = loo
p0,r0,th = fit(asks)
R['ask_model'] = dict(grid=GRID.tolist(), p0=[round(float(x),6) for x in p0], rate0=round(float(r0),5), pull_max=round(float(th[0]),4), pull_decay_up=round(float(th[1]),4), pull_decay_down=round(float(th[2]),4), dropout=round(float(th[3]),4), median_gift=float(GRID[np.searchsorted(np.cumsum(p0),.5)]))
json.dump(R, open(f'{OUT}/ask_policy.json','w'), indent=1)
if __name__ == '__main__':
    print(json.dumps({k:R[k] for k in ('n_visits','n_donors','gift_cap_eur','tip_cap_eur')}))
    for k,v in R['tip'].items(): print('tip',k,v)
    for k,v in R['ask'].items(): print('ask',k,v)
    print(R['tip_choice'])
    for k,v in R['policy'].items(): print(f'{k:26s}',v)
    print(R['policy_choice_fixed'])
    for r in loo: print(r)
    print({k:v for k,v in R['ask_model'].items() if k not in('grid','p0')})
