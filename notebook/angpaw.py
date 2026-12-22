# ---
# jupyter:
#   jupytext: {text_representation: {extension: .py, format_name: percent}}
#   kernelspec: {display_name: Python 3, language: python, name: python3}
# ---
# %% [markdown]
# # AngPaw: the evidence behind a money packet that feeds rescues
#
# AngPaw lets a pet owner put their pet on a money packet. Each friend who opens it gives a share to one of three rescue animals. This notebook holds every analysis and model behind the live site, in the order a visitor meets them:
#
# 1. **What should we suggest?** A randomized experiment with 684,048 donation-page visits.
# 2. **Which animals should be dealt?** Chance of waiting more than 100 days, from PetFinder.my listings.
# 3. **Can a cheat steer a sponsor's money?** A simulation of the dealing rule and the check that watches it.
# 4. **Does the cut-out work on photos it has never seen?** Held-out tests of the on-device vision model.
# 5. **What could a month bring in?** Ranges, not promises.
#
# Each section starts with the answer, then shows how we got it, what we compared it with, and where it fails.
# %%
import json, os, sys, warnings, urllib.request, zipfile, glob, time
import numpy as np, pandas as pd, matplotlib.pyplot as plt
from scipy.optimize import minimize
warnings.filterwarnings('ignore'); T0 = time.time()
GREEN, INK, GOLD, SOFT = '#1D7A63', '#143A31', '#E0A400', '#9DB8AF'
plt.rcParams.update({'figure.dpi': 110, 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': SOFT, 'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left'})
WORK = os.environ.get('ANGPAW_WORK', '/kaggle/working' if os.path.isdir('/kaggle/working') else '.'); INPUT = os.environ.get('ANGPAW_INPUT', '/kaggle/input')
FILES = {}                                              # one walk over the inputs, skipping the picture folders
for root, dirs, names in os.walk(INPUT):
    dirs[:] = [x for x in dirs if not any(w in x for w in ('images', 'metadata', 'sentiment'))]
    for n in names:
        if not n.endswith(('.jpg', '.png')): FILES.setdefault(n, []).append(os.path.join(root, n))
def find(name): return sorted(FILES[name])[0] if name in FILES else None
def get(name, url):
    p = find(name)
    if p: return p
    p = f'{WORK}/{name}'
    if not os.path.exists(p): urllib.request.urlretrieve(url, p)
    return p
RESULT = {}
# %% [markdown]
# ## 1. What should we suggest?
#
# **Answer.** Suggest 15% for the platform, and start low on the gift. Going from 5% to 15% raised the platform's income by about 80% and did not reduce what the causes received. A high suggested gift lost about 4% of givers and raised no extra money.
#
# The data is a real experiment by Altmann, Falk, Heidhues, Jayaraman and Teirlinck (*Review of Economics and Statistics*, 2019; Harvard Dataverse doi:10.7910/DVN/DHKQ7B, CC0). A large online giving platform gave each visitor one of 12 versions of its donation page at random: no suggested gift or €10, €20, €50, crossed with a suggested share of 5%, 10% or 15% for the platform. PetFinder.my has the same problem: donors give to a rescuer, but someone must also pay for the platform.
# %%
COLS = ['default_donation','default_codonation','receiver_type','tax_deductible','donate','donated_amount','codonated_amount','codonated_pct']; small = find('defaults_donations_small.csv.gz') or find('defaults_donations_small.csv')   # the same rows, eight columns
d = pd.read_csv(small, usecols=COLS)[COLS] if small else pd.read_csv(get('defaults_donations.tab', 'https://dataverse.harvard.edu/api/access/datafile/3224831'), sep='\t', usecols=COLS)[COLS]
d.columns = ['ask','share','kind','tax','gave','gift','platform','platform_pct']
print(f'{len(d):,} visits, {int(d.gave.sum()):,} gifts'); d.groupby(['ask','share']).agg(visits=('gave','size'), givers_per_1000=('gave', lambda s: 1000*s.mean()), gift_per_1000=('gift', lambda s: 1000*s.mean()), platform_per_1000=('platform', lambda s: 1000*s.mean())).round(1)
# %% [markdown]
# A few very large gifts (up to €7,510) swing the averages, so the main comparisons cap gifts at the 99.8th percentile of visits and platform shares at their 99th percentile. Uncapped numbers are shown beside them.
# %%
CAP = float(d.gift.quantile(.998)); PCAP = float(d.loc[d.platform>0,'platform'].quantile(.99)); d['gift_c'] = d.gift.clip(upper=CAP); d['platform_c'] = d.platform.clip(upper=PCAP)
def lift(a, b):
    ma, mb = a.mean(), b.mean(); va, vb = a.var(ddof=1)/len(a), b.var(ddof=1)/len(b); r = ma/mb-1; se = np.sqrt(va/mb**2 + ma**2*vb/mb**4); return r, r-1.96*se, r+1.96*se
rows = []
for label, col, x, y in (('Platform share 15% vs 5%','share',15,5), ('Platform share 15% vs 10%','share',15,10), ('Suggested gift 50 vs none','ask',50,0), ('Suggested gift 20 vs none','ask',20,0), ('Suggested gift 10 vs none','ask',10,0)):
    A, B = d[d[col]==x], d[d[col]==y]
    rows.append([label]+['{:+.1%} [{:+.1%}, {:+.1%}]'.format(*lift(A[c],B[c])) for c in ('gave','gift_c','gift','platform_c','platform')])
main = pd.DataFrame(rows, columns=['Comparison','Givers','To causes (capped)','To causes (raw)','To platform (capped)','To platform (raw)']).set_index('Comparison'); RESULT['share_15_vs_5_platform'] = lift(d[d.share==15].platform_c, d[d.share==5].platform_c); main
# %%
fig, ax = plt.subplots(1, 2, figsize=(9, 2.7))
for a, col, t in ((ax[0],'platform_c','Income for the platform'), (ax[1],'gift_c','Gifts to the causes')):
    g = d.groupby('share')[col]; m, se = 1000*g.mean(), 1000*g.sem(); a.barh([f'{k}%' for k in m.index], m, xerr=1.96*se, color=GREEN, height=.55, error_kw=dict(ecolor=INK, lw=1.2, capsize=3))
    for i, v in enumerate(m): a.text(v+1.96*se.iloc[i]+m.max()*.02, i, f'{v:,.0f}', va='center', fontweight='bold')
    a.set_title(t); a.set_xlabel('Euro per 1,000 visits'); a.set_xlim(0, m.max()*1.2); a.invert_yaxis()
ax[0].set_ylabel('Suggested share'); plt.tight_layout(); plt.show()
# %% [markdown]
# **Does a smarter, personalised suggestion help?** Every visit had a known 1-in-12 chance of each version, so we can score any policy on held-out visits by averaging the visits where chance happened to agree with it. We compare one fixed choice with a policy that learns the best version for each of six page types.
# %%
rng = np.random.default_rng(20261222); d['arm'] = d.ask.astype(str)+'/'+d.share.astype(str); d['page'] = d.kind+d.tax.map({0.0:'', 1.0:' +tax'}); d['fold'] = rng.integers(0, 10, len(d)); d['total'] = d.gift_c+d.platform_c
val = {k: [] for k in ('No suggestion, 5% share', 'One of the 12 at random', 'Best single version', 'Best version for each page type', 'AngPaw: low suggestion, 15% share')}
for f in range(10):
    tr, te = d[d.fold!=f], d[d.fold==f]; best = tr.groupby('arm').total.mean().idxmax(); g = tr.groupby(['page','arm']).total.agg(['mean','size','var']).reset_index(); M, P, G = tr.groupby('arm').total.mean(), tr.groupby('page').total.mean(), tr.total.mean()
    g['prior'] = g.arm.map(M)*g.page.map(P)/G; g['se2'] = g['var']/g['size']; t2 = max(1e-9, ((g['mean']-g.prior)**2-g.se2).mean()); g['post'] = (g['mean']*t2+g.prior*g.se2)/(t2+g.se2); pick = g.loc[g.groupby('page').post.idxmax()].set_index('page').arm
    for k, s in zip(val, (te.arm=='0/5', te.arm==te.arm, te.arm==best, te.arm==te.page.map(pick), te.ask.isin([10,20])&(te.share==15))): val[k].append(te.loc[s,'total'].values)
pd.DataFrame({k: dict(held_out_visits=len(np.concatenate(v)), euro_per_1000=round(1000*np.concatenate(v).mean()), plus_minus=round(1960*np.concatenate(v).std()/len(np.concatenate(v))**.5)) for k, v in val.items()}).T
# %% [markdown]
# The personalised policy does not beat one good version, and the intervals of all the sensible policies overlap. So AngPaw uses one setting for everyone. (The best single version is also flattered: it was picked because it looked best.)
#
# **What about amounts nobody has tested?** AngPaw suggests festive amounts such as RM 28 or RM 88. We fit a small model of how a suggestion moves gifts: some people switch to the suggested amount, more readily when it is close to what they had in mind, and some leave when it is far above. The test: hide one page type and one suggested amount, fit on the rest, and predict the hidden cell.
# %%
GRID = np.array([1,2,3,5,7.5,10,12.5,15,20,25,30,35,40,50,60,75,100,125,150,200,250,300,500,1000,2500.]); LG = np.log(GRID); edges = np.concatenate([[0], np.sqrt(GRID[1:]*GRID[:-1]), [1e9]]); tb = lambda x: np.clip(np.digitize(x, edges)-1, 0, len(GRID)-1)
gv = d[d.gave==1]; C = sorted(d.page.unique()); cnt = {(c,a): np.bincount(tb(gv[(gv.page==c)&(gv.ask==a)].gift.values), minlength=len(GRID)).astype(float) for c in C for a in (0,10,20,50)}; vis = {(c,a): int(((d.page==c)&(d.ask==a)).sum()) for c in C for a in (0,10,20,50)}
glob_ = sum(cnt[c,0] for c in C); glob_ = glob_/glob_.sum(); P0 = {c: (cnt[c,0]+30*glob_)/(cnt[c,0].sum()+30) for c in C}; R0 = {c: cnt[c,0].sum()/vis[c,0] for c in C}
def pred(c, a, th, kind):
    p, i, dist = P0[c], int(tb(np.array([a]))[0]), np.log(a)-LG
    if kind=='no effect': return p*R0[c]
    if kind=='same pull everywhere': q = p*(1-th[0]); q[i] += th[0]; return q*R0[c]*(1-th[1])
    stay = p-np.clip(th[2]*np.maximum(dist,0),0,.9)*p; mv = stay*th[0]*np.exp(-th[1]*np.abs(dist)); q = stay-mv; q[i] += mv.sum(); return q*R0[c]
def nll(th, cells, kind):
    if kind!='no effect' and ((np.array(th)<0).any() or th[0]>.95): return 1e12
    s = 0
    for k in cells: q = np.clip(pred(*k, th, kind),1e-9,None); s -= (cnt[k]*np.log(q)).sum()+(vis[k]-cnt[k].sum())*np.log(1-q.sum())
    return s
fit = lambda cells, kind: [] if kind=='no effect' else minimize(nll, [.15,.02] if kind=='same pull everywhere' else [.2,.6,.03], args=(cells,kind), method='Nelder-Mead', options=dict(maxiter=4000)).x
cells = [(c,a) for c in C for a in (10,20,50)]; loss = {k: np.array([nll(fit([y for y in cells if y!=x], k), [x], k) for x in cells]) for k in ('no effect','same pull everywhere','pull fades with distance')}
adv = loss['same pull everywhere']-loss['pull fades with distance']; bs = [rng.choice(adv, len(adv)).sum() for _ in range(4000)]; th = fit(cells, 'pull fades with distance'); RESULT['ask_params'] = [round(float(x),4) for x in th]
print('Held-out log-likelihood gained over "no effect":', {k: round(float((loss['no effect']-v).sum()),1) for k, v in loss.items()}); print(f'Distance beats a flat pull in {(adv>0).sum()} of {len(adv)} hidden cells; total gain {adv.sum():.1f}, 95% interval {np.percentile(bs,2.5):.1f} to {np.percentile(bs,97.5):.1f}'); print('pull, fade, drop-out:', RESULT['ask_params'])
# %% [markdown]
# Suggestions clearly matter for hidden cells. The distance term helps in most of them, but its interval reaches zero, so we treat it as a sensible default and not as a discovery.
#
# **Limits.** Gifts in euros, on a website, and donation pages rather than packets. The direction of these effects is our starting point in Malaysia; the size has to be learned there.
# %% [markdown]
# ## 2. Which animals should be dealt?
#
# **Answer.** Listings with a high predicted chance of waiting more than 100 days are dealt more often. The model ranks clearly better than age alone or a logistic regression, and its probabilities can be taken at face value.
# %%
import lightgbm as lgb
from sklearn.model_selection import StratifiedGroupKFold; from sklearn.linear_model import LogisticRegression; from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
cand = [p for p in sorted(FILES.get('train.csv', [])) if 'RescuerID' in open(p, encoding='utf8').readline()]
if cand:
    L = pd.read_csv(cand[0]); L['dog'] = (L.Type==1).astype(int); L['female'] = (L.Gender==2).astype(int); yes = {1:1, 2:-1, 3:0}; L['jab'], L['neutered'] = L.Vaccinated.map(yes), L.Sterilized.map(yes); L['unwell'] = (L.Health>1).astype(int); L['size'], L['fur'] = L.MaturitySize, L.FurLength; L['mixed'] = L.Breed1.isin([307,264,265,266]).astype(int); L['photos'] = L.PhotoAmt; extra = pd.DataFrame(dict(many=L.Quantity, dewormed=L.Dewormed.map(yes), video=(L.VideoAmt>0).astype(int), named=L.Name.notna().astype(int), colours=(L.Color2>0).astype(int)+(L.Color3>0).astype(int), breed=L.Breed1, state=L.State, free=(L.Fee==0).astype(int))); group, source = L.RescuerID, 'full competition data, no rescuer in both train and test'
else:
    z = get('petfinder-mini.zip', 'https://storage.googleapis.com/download.tensorflow.org/data/petfinder-mini.zip'); L = pd.read_csv(zipfile.ZipFile(z).open('petfinder-mini/petfinder-mini.csv')); L['dog'] = (L.Type=='Dog').astype(int); L['female'] = (L.Gender=='Female').astype(int); yes = {'Yes':1,'No':-1,'Not Sure':0}; L['jab'], L['neutered'] = L.Vaccinated.map(yes), L.Sterilized.map(yes); L['unwell'] = (L.Health!='Healthy').astype(int); L['size'] = L.MaturitySize.map({'Small':1,'Medium':2,'Large':3}); L['fur'] = L.FurLength.map({'Short':1,'Medium':2,'Long':3}); L['mixed'] = L.Breed1.fillna('').str.contains('Mixed|Domestic').astype(int); L['photos'] = L.PhotoAmt; extra = None; group, source = pd.Series(np.arange(len(L))), 'public petfinder-mini sample, which has no rescuer IDs'
y = (L.AdoptionSpeed==4).astype(int).values; X = pd.DataFrame(dict(dog=L.dog, age=np.log1p(L.Age.clip(upper=180)), baby=(L.Age<=3).astype(int), female=L.female, size=L['size'].fillna(2), fur=L.fur.fillna(1), jab=L.jab.fillna(0), neutered=L.neutered.fillna(0), unwell=L.unwell, fee=np.log1p(L.Fee), mixed=L.mixed, photos=np.log1p(L.photos), words=np.log1p(L.Description.fillna('').str.split().str.len())))
print(source, '|', f'{len(L):,} listings, {y.mean():.1%} still waiting after 100 days')
P = {k: np.zeros(len(y)) for k in ('Same chance for all','Age only','Logistic regression','Gradient boosting') + (('Gradient boosting, 8 more fields',) if extra is not None else ())}; mk = lambda: lgb.LGBMClassifier(n_estimators=260, learning_rate=.035, num_leaves=15, min_child_samples=60, subsample=.8, subsample_freq=1, colsample_bytree=.8, reg_lambda=5, verbose=-1, random_state=1)
for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=5).split(X, y, group):
    P['Same chance for all'][te] = y[tr].mean(); P['Age only'][te] = make_pipeline(StandardScaler(), LogisticRegression()).fit(X.iloc[tr][['age','baby','dog']], y[tr]).predict_proba(X.iloc[te][['age','baby','dog']])[:,1]; P['Logistic regression'][te] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:,1]; P['Gradient boosting'][te] = mk().fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:,1]
    if extra is not None: Z = pd.concat([X, extra], axis=1); P['Gradient boosting, 8 more fields'][te] = mk().fit(Z.iloc[tr], y[tr]).predict_proba(Z.iloc[te])[:,1]
tab = pd.DataFrame({k: dict(AUC=roc_auc_score(y,p), average_precision=average_precision_score(y,p), Brier=brier_score_loss(y,p)) for k, p in P.items()}).T.round(4); RESULT['wait'] = dict(source=source, **{k: float(v) for k, v in tab.loc['Gradient boosting'].items()}, table=tab.to_dict('index')); print(tab.to_string()); tab
# %%
p = P['Gradient boosting']; q = pd.qcut(p, 10, labels=False, duplicates='drop'); cal = pd.DataFrame(dict(predicted=p, happened=y, q=q)).groupby('q').mean(); seg = {'cats':X.dog==0,'dogs':X.dog==1,'3 months or younger':X.baby==1,'over 2 years':L.Age>24,'no photo':L.photos==0,'1 or 2 photos':L.photos.between(1,2),'5 or more photos':L.photos>=5,'unwell or injured':X.unwell==1}
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2)); ax[0].plot([0,.8],[0,.8], color=SOFT, lw=1); ax[0].plot(cal.predicted, cal.happened, 'o-', color=GREEN, lw=2, ms=6); ax[0].set(title='Predicted against actual', xlabel='Predicted chance of waiting over 100 days', ylabel='Share that did')
print(cal.round(3).to_string()); s = pd.DataFrame({k: dict(n=int(m.sum()), auc=roc_auc_score(y[m],p[m]) if y[m].min()!=y[m].max() else np.nan) for k, m in seg.items()}).T; ax[1].barh(s.index, s.auc, color=GREEN, height=.6); ax[1].axvline(.5, color=INK, lw=1); [ax[1].text(v+.01, i, f'{v:.2f}  (n={int(n):,})', va='center') for i, (v, n) in enumerate(zip(s.auc, s.n))]; ax[1].set(title='AUC by group (0.5 is a coin toss)', xlim=(0,1.05)); ax[1].invert_yaxis(); plt.tight_layout(); plt.show()
# %% [markdown]
# The live demo's 18 fictional animals get their waiting score from this model:
# %%
demo = find('demo_animals.json')
if demo:
    A = pd.DataFrame(json.load(open(demo))); F = pd.DataFrame(dict(dog=(A.sp=='dog').astype(int), age=np.log1p(A.months), baby=(A.months<=3).astype(int), female=(A.sex=='female').astype(int), size=2, fur=1, jab=np.where(A.need.isin(['jab','both']),-1,1), neutered=np.where(A.need.isin(['neuter','both']),-1,1), unwell=A.unwell, fee=0., mixed=1, photos=np.log1p(2), words=np.log1p(A.words)))[X.columns]
    A['wait'] = mk().fit(X, y).predict_proba(F)[:,1].round(3); RESULT['demo_wait'] = dict(zip(A.id, A.wait.astype(float))); display(A[['id','sp','months','need','wait']].sort_values('wait', ascending=False).reset_index(drop=True))
# %% [markdown]
# **How it is used, and how it is not.** The score only changes how often an animal is dealt. It never hides an animal, never changes a goal, and one card in five is dealt by pure chance. The label is old (the listings are from an earlier competition) and "still waiting" also covers listings that were abandoned.
# %% [markdown]
# ## 3. Can a cheat steer a sponsor's money?
#
# **Answer.** With random hands, a rescuer who sends helpers to a sponsor's drop can steer about a tenth of what those helpers touch; if visitors could pick any animal it would be all of it. A check that uses family packets as the control group catches heavy cheating within a few hundred opens and rarely troubles honest rescuers. Light cheating is usually missed, and costs about 1% of the drop.
#
# This is an independent Python version of the rules in the site's `core.js`; the two should agree.
# %%
from numba import njit
@njit(cache=True)
def deal(w, resc, spec, u):
    n = len(w); p = .8*w/w.sum()+.2/n; hand = np.full(3,-1); used = np.zeros(n, np.bool_)
    for k in range(3):
        m = 0.
        for i in range(n):
            if not used[i] and not (k>0 and resc[i]==resc[hand[0]]) and not (k>1 and resc[i]==resc[hand[1]]): m += p[i]
        r = u[k]*m; last = -1
        for i in range(n):
            if not used[i] and not (k>0 and resc[i]==resc[hand[0]]) and not (k>1 and resc[i]==resc[hand[1]]):
                last = i; r -= p[i]
                if r<=0: break
        hand[k] = last; used[last] = True
    if spec[hand[0]]==spec[hand[1]]==spec[hand[2]]:
        m = 0.
        for i in range(n):
            if not used[i] and spec[i]!=spec[hand[0]] and resc[i]!=resc[hand[0]] and resc[i]!=resc[hand[1]]: m += p[i]
        if m>0:
            r = u[3]*m; last = hand[2]
            for i in range(n):
                if not used[i] and spec[i]!=spec[hand[0]] and resc[i]!=resc[hand[0]] and resc[i]!=resc[hand[1]]:
                    last = i; r -= p[i]
                    if r<=0: break
            hand[2] = last
    for i in (2,1):
        j = int(u[3+i]*(i+1)); hand[i], hand[j] = hand[j], hand[i]
    return hand
@njit(cache=True)
def tail(od, hits):                                      # exact chance of at least this many picks
    d = np.zeros(len(od)+1); d[0] = 1.
    for t in range(len(od)):
        for i in range(t+1, 0, -1): d[i] = d[i]*(1-od[t])+d[i-1]*od[t]
        d[0] *= 1-od[t]
    return d[hits:].sum()
@njit(cache=True)
def world(seed, fraud, opens, allow):
    np.random.seed(seed); nR, per = 30, 2; n = nR*per; resc = np.arange(n)//per; spec = (np.random.random(n)<.5).astype(np.int64); w = np.exp(1.6*(.1+.5*np.random.random(n)-.3)+1.6); charm = .55*np.random.randn(n); est, cnt = np.zeros(n), np.zeros(n); pos = np.array([.08,0.,-.08])
    O = np.zeros((nR, opens)); K = np.zeros(nR, np.int64); hit = np.zeros(nR, np.int64); bad = st = 0; caught = -1; honest = 0
    for t in range(2*opens):
        drop = t%2==1; h = deal(w, resc, spec, np.random.random(6)); helper = drop and np.random.random()<fraud; own = -1
        for k in range(3):
            if resc[h[k]]==0: own = k
        if helper and own>=0: c = own
        else:
            s = np.exp(charm[h]+pos); s /= s.sum(); r = np.random.random(); c = 0 if r<s[0] else (1 if r<s[0]+s[1] else 2)
        if helper: bad += 1; st += resc[h[c]]==0
        e = np.exp(est[h]+pos); e /= e.sum()
        if drop:
            for k in range(3): g = resc[h[k]]; l = np.log(e[k]/(1-e[k]))+allow; O[g,K[g]] = 1/(1+np.exp(-l)); K[g] += 1; hit[g] += k==c
        else:
            for k in range(3): i = h[k]; est[i] += .9/(1+cnt[i]/12)*((1. if k==c else 0.)-e[k])-.01*est[i]; cnt[i] += 1
        m = (t+1)//2
        if drop and m%100==0:
            pv = np.array([tail(O[g,:K[g]],hit[g]) if K[g]>=12 else 1. for g in range(nR)]); o = np.argsort(pv); cut = -1
            for r_ in range(nR):
                if pv[o[r_]]<=.01*(r_+1)/nR: cut = r_
            held = o[:cut+1]
            if caught<0 and (held==0).any(): caught = m
            if m==opens: honest = (held!=0).sum() if fraud>0 else len(held)
    return caught, honest, (st/bad if bad else 0.)
rows = []
for f in (0,.1,.2,.4):
    R = np.array([world(s, f, 3000, .15) for s in range(150)]); c = R[:,0][R[:,0]>0]; rows.append({'Helpers among openers': f'{f:.0%}', 'Caught within 3,000 opens': '' if f==0 else f'{len(c)/150:.0%}', 'Typical opens until caught': '' if f==0 or len(c)==0 else int(np.median(c)), 'Honest rescuers held': f'{R[:,1].sum()/150/(29 if f else 30):.2%}', 'Share the helpers could steer': '' if f==0 else f'{R[:,2].mean():.1%}'})
RESULT['steering'] = rows; pd.DataFrame(rows).set_index('Helpers among openers')
# %% [markdown]
# **What we changed after testing.** The first version learned each animal's charm from every open, including the cheating. It then expected the cheat's animal to be picked and flagged almost nothing. Learning only from family packets fixed that, because nobody gains by cheating with their own family's packet.
#
# **Limits.** Simulated people and simulated cheats. A cheat who works slowly across many drops would take longer to see. A held rescuer is always checked by a person and nothing is taken away.
# %% [markdown]
# ## 4. Does the cut-out work on photos it has never seen?
#
# **Answer.** Yes on ordinary pet photos, less so on busy ones. Its cut-out overlaps the true outline by 96% on pet photos and 81% on everyday scenes; a general background remover of similar size reaches 87% and 60%. It struggles most when the pet is small, half hidden or one of several. The other tools were not trained for pets, so this shows what the task needs, not that they are poor tools.
#
# The site's vision model has 2.9 million parameters and four outputs: the outline of the pet, the head region, whether there is a pet, and cat or dog. It was trained on Oxford-IIIT Pet and COCO photos (training code: `ml/train_pawcut.py` in the repository). The table below is read from the evaluation run stored with the model.
# %%
ev = find('pawcut_eval.json') or f'{WORK}/pawcut_eval.json'
if os.path.exists(ev):
    E = json.load(open(ev)); S = E['cutout']; nm = {'pawcut':'AngPaw model (all photos)','pawcut_same_400':'AngPaw model (same photos as the tools below)','grabcut':'GrabCut, a classic method (400)','voc_mobilenet':'Off-the-shelf MobileNet segmenter, 12 MB (400)', 'u2netp':'U2-Net small, a general background remover (400)','ellipse':'An ellipse in the middle'}
    v = lambda x: x['iou'] if isinstance(x, dict) else x; print(E['n']); display(pd.DataFrame({'Studio-like pet photos (Oxford test)': {nm[k]: v(S['oxford'][k]) for k in nm}, 'Everyday scenes (COCO val)': {nm[k]: v(S['coco'][k]) for k in nm}}).round(3))
    print('Weakest cases:'); display(pd.DataFrame({s: {k: f"{x['iou']} (n={x['n']})" for k, x in S[s]['slices'].items()} for s in S})); print('Head box:', E['head']); print('Cat or dog accuracy:', E['species']); print('Is there a pet:', {k: E['is_pet'][k] for k in ('auc','pets_accepted','no_pet_rejected')})
else: print('Attach the AngPaw model dataset to show this section.')
# %% [markdown]
# ## 5. What could a month bring in?
#
# **Answer.** For every 1,000 active users, a middle estimate of about RM 330 a month for the animals and RM 30 for PetFinder.my after bank fees. The models run on visitors' phones, and one packet opened by five friends takes 23 requests, about 1,180 row reads and 153 row writes on Cloudflare's runtime, so the free plan carries about 650 packets a day and running costs are close to zero. The range is wide because nobody has measured the most important number yet: how many people send a packet.
# %%
r = np.random.default_rng(12); N = 200_000; tri = lambda a,m,b: r.triangular(a,m,b,N); lu = lambda a,b: np.exp(r.uniform(np.log(a),np.log(b),N))
send, amt, friends, opn, top, topamt, chain = lu(.003,.02), tri(10,20,40), tri(3,5,8), tri(.4,.6,.85), tri(.01,.03,.08), tri(5,7,12), tri(.005,.02,.05); drop = lu(.05,.5)*tri(.3,.5,1.); keep = tri(.45,.54,.62)
packs = 1000*send/(1-np.minimum(.8, friends*opn*chain)); opens = packs*friends*opn; paid, tops, spons = packs*amt, opens*top*topamt, 1000*drop; fee = .012*((paid+tops)*(1+.15*keep)+1.15*spons); animals = paid+tops+spons; plat = .15*keep*(paid+tops)+.15*spons-fee
eco = pd.DataFrame({k: np.percentile(v,[5,50,95]) for k, v in {'Packets filled':packs,'People who meet a rescue for free':opens,'To the animals (RM)':animals,'  from packet senders':paid,'  from sponsors':spons,'  from friends adding their own':tops,'To PetFinder.my after bank fees (RM)':plat,'Bank fees (RM)':fee}.items()}, index=['low (5%)','middle','high (95%)']).T.round(1); RESULT['month_per_1000_users'] = eco.loc['To the animals (RM)'].tolist(); print(eco.to_string()); eco
# %%
rk = lambda v: np.argsort(np.argsort(v)); dr = pd.Series({k: np.corrcoef(rk(v), rk(animals))[0,1] for k, v in {'Share of users who fill a packet':send,'Money from sponsors':drop,'Size of a packet':amt,'Friends who send one on':chain,'Friends per packet':friends}.items()}).sort_values(); fig, ax = plt.subplots(figsize=(7,2.4)); ax.barh(dr.index, dr, color=GREEN, height=.55); [ax.text(v+.01, i, f'{v:.2f}', va='center') for i, v in enumerate(dr)]; ax.set(title='What the estimate depends on most', xlabel='Rank correlation with money for the animals', xlim=(0,1)); plt.tight_layout(); plt.show()
# %% [markdown]
# Assumptions: 0.3% to 2% of users fill a packet in a month; packets of RM 10 to 40 for 3 to 8 friends; 40% to 85% open; 1% to 8% of openers add RM 5 to 12; 5% to 50% of users open a sponsor share worth RM 0.30 to 1; 54% keep the suggested 15% (the rate in section 1); DuitNow QR at 1.2%. A pilot with real people will replace the first four.
# %%
json.dump(RESULT, open(f'{WORK}/angpaw_results.json','w'), indent=1, default=float); print(json.dumps(RESULT, indent=1, default=float)); print(f'Finished in {time.time()-T0:.0f} seconds')
