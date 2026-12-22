# ---
# jupyter:
#   jupytext: {text_representation: {extension: .py, format_name: percent}}
#   kernelspec: {display_name: Python 3, language: python, name: python3}
# ---
# %% [markdown]
# # AngPaw: the evidence behind a money packet that feeds rescues
#
# AngPaw (https://angpaw.pages.dev) lets a pet owner put their pet on a money packet. Each friend who opens it gives a share to one of three rescue animals. This notebook holds every analysis and model behind the live site, in the order a visitor meets them. Each section starts with its answer, then shows how we got it, what we compared it with, and where it fails.
#
# | Question | Answer | Measured on |
# |---|---|---|
# | 1. Does the photo tool work on PetFinder.my photos? | It finds the animal in 99.6% of them. Cat or dog is right 98.1% of the time after retraining on these photos, up from 95.4% (Google's cloud labels: 98.9%). | 14,652 listing photos |
# | 2. What should we suggest? | A 15% share for the platform. Against 5%, it raised the platform's income by 80% (95% interval 65% to 95%), and the causes received no less. | 684,048 randomized visits to a donation page |
# | 3. Which animals should be dealt? | Those likely to wait longest, gently favoured. 40% of the cards go to animals that really waited over 100 days, against 28% by chance. | 14,993 listings |
# | 4. Can a cheat steer a sponsor's money? | Only about 11% of what his helpers open, or 27% if he lists only animals the score favours. Checks catch the large cases. | simulation of the site's rules |
# | 5. What could a month bring in? | About RM 331 per 1,000 active users for the animals (RM 142 to 684), on assumptions that a pilot still has to test. | simulation |
#
# **What the live site takes from this notebook.** `wait_model.json` (section 3) runs on the page for rescuers and decides how often an animal is dealt. `dog_readout.json` (section 1) is the cat-or-dog step of the photo tool. `angpaw_results.json` holds the numbers shown on the page "How it works".
# %%
import json, os, sys, warnings, urllib.request, zipfile, glob, time, struct, hashlib, base64, zlib
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd, matplotlib.pyplot as plt, cv2, torch, torch.nn.functional as F
from scipy.optimize import minimize
warnings.filterwarnings('ignore'); T0 = time.time()
GREEN, INK, GOLD, SOFT, RED = '#1D7A63', '#143A31', '#E0A400', '#9DB8AF', '#C81E32'
plt.rcParams.update({'figure.dpi': 110, 'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.edgecolor': SOFT, 'axes.labelcolor': INK, 'text.color': INK, 'xtick.color': INK, 'ytick.color': INK, 'axes.titleweight': 'bold', 'axes.titlelocation': 'left'})
WORK = os.environ.get('ANGPAW_WORK', '/kaggle/working' if os.path.isdir('/kaggle/working') else '.'); INPUT = os.environ.get('ANGPAW_INPUT', '/kaggle/input')
FILES, BIG = {}, {}                                     # one walk over the inputs, stepping over the picture folders
for root, dirs, names in os.walk(INPUT, followlinks=True):
    for x in dirs:
        if any(w in x for w in ('images', 'metadata', 'sentiment')): BIG.setdefault(x, os.path.join(root, x))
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
# The PetFinder.my listings, used in sections 1 and 3:
# %%
cand = [p for p in sorted(FILES.get('train.csv', [])) if 'RescuerID' in open(p, encoding='utf8').readline()]; yes = {1: 1, 2: -1, 3: 0}
L = pd.read_csv(cand[0]); L['words'] = L.Description.fillna('').str.split().str.len(); late = (L.AdoptionSpeed == 4).astype(int).values; group = L.RescuerID
print(f'{len(L):,} listings from {group.nunique():,} rescuers, {(L.PhotoAmt > 0).sum():,} with a photo, {late.mean():.1%} still waiting after 100 days'); L.head(3)[['Type','Age','Breed1','Gender','MaturitySize','FurLength','Vaccinated','Sterilized','Health','Quantity','Fee','PhotoAmt','AdoptionSpeed']]
# %% [markdown]
# ## 1. Does the photo tool work on real PetFinder.my photos?
#
# **Answer.** Yes. It finds the animal in 99.6% of 14,652 listing photos. Cat or dog was right in 95.4% of them when the model had never seen a PetFinder.my photo. After we retrained that one step on these listings it is right in 98.1%, measured on rescuers it had not learned from. Google's cloud vision labels, made on a server, are right in 98.9%.
#
# When someone puts a pet on a packet, or a rescuer adds an animal, a 3 MB model runs on their phone. It has 2.9 million parameters and four outputs: the outline of the pet, the head region, whether there is a pet at all, and cat or dog. It was trained on Oxford-IIIT Pet and COCO photos. It had never seen a PetFinder.my photo, which makes the competition's listing photos an honest test: ordinary phone pictures taken by thousands of rescuers.
#
# The class below runs `pawcut.paw`, the file the website sent to phones before this notebook. The site now sends the same file with the read-out that is retrained further down.
# %%
import struct, json, numpy as np, torch, torch.nn.functional as F, cv2
class Paw:
    """Runs the very file the website ships (pawcut.paw), so the test is about the product and not about a cousin of it."""
    def __init__(s, path):
        b = open(path, 'rb').read(); hl, fl, il = struct.unpack('<III', b[4:16]); s.H = H = json.loads(b[16:16+hl]); f = np.frombuffer(b, np.float32, fl//4, 16+hl); q = np.frombuffer(b, np.int8, il, 16+hl+fl)
        s.w = {o: torch.tensor(q[k:k+r*c].reshape(r, c)*f[e:e+r, None]) for o, r, c, _, e, k in H['w']}; s.b = {o: torch.tensor(f[e:e+n].copy()) for o, n, e in H['b']}
    @torch.no_grad()
    def __call__(s, x):
        T = {s.H['input']: x}; seen_by_head = []
        for op, a, b, o, ci, co, h, w, k, st, W, B in s.H['prog']:
            t = T[a]
            if op in (1, 2, 3): g = ci if op == 3 else 1; k = 1 if op == 2 else k; r = F.conv2d(t, s.w[W].reshape(co, ci//g, k, k), s.b[B], st, k//2, 1, g)
            elif op == 4: r = F.relu(t) if k == 1 else F.hardswish(t)
            elif op == 5: m = F.relu(F.linear(t.mean((2, 3)), s.w[W], s.b[W+k*ci])); r = t*F.hardsigmoid(F.linear(m, s.w[W+k*ci+k], s.b[W+k*ci+k+ci*k]))[..., None, None]
            elif op == 6: r = t+T[b]
            elif op == 7: r = torch.cat([t, T[b]], 1)
            elif op == 8: r = F.interpolate(t, scale_factor=2, mode='bilinear', align_corners=False)
            elif op == 9: seen_by_head.append(t); r = F.linear(t, s.w[W], s.b[B])
            elif op == 10: r = t.mean((2, 3))
            T[o] = r
        return T[s.H['mask']], torch.sigmoid(T[s.H['cls']]), seen_by_head[0]
MU, SD = np.array([.485, .456, .406], np.float32)*255, np.array([.229, .224, .225], np.float32)*255
def fit256(im):                                            # same framing as the site: longest side to 256, centred on black
    h, w = im.shape[:2]; k = 256/max(h, w); nh, nw = max(1, round(h*k)), max(1, round(w*k)); o = np.zeros((256, 256, 3), np.uint8); y, x = (256-nh)//2, (256-nw)//2; o[y:y+nh, x:x+nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR); return o, (y, x, nh, nw)
def batch(ims): return torch.from_numpy(((np.stack(ims).astype(np.float32)-MU)/SD).transpose(0, 3, 1, 2))

# %%
IMG, META = BIG.get('train_images'), BIG.get('train_metadata'); NET = Paw(find('pawcut.paw')); has = (L.PhotoAmt > 0).values; EMB = np.zeros((len(L), 272), np.float32); PHOTO = pd.DataFrame(np.nan, index=L.index, columns=['pet','dog','fills','blob','pieces','head','bright','contrast','sharp','busy','pixels','tall']); KEEP = {}
def load(i):
    im = cv2.imread(f'{IMG}/{L.PetID[i]}-1.jpg')
    return None if im is None else (*fit256(im[..., ::-1]), im.shape[:2])
def measure(f, box, size, M, c):                        # plain measurements of the photo and of the animal in it
    t, l, nh, nw = box; m = (M[0] > 0).astype(np.uint8); n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=4); a = st[1:, 4] if n > 1 else np.array([0]); W = (slice(t//2, max(t//2+1, (t+nh)//2)), slice(l//2, max(l//2+1, (l+nw)//2)))
    g = cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.float32); lap = cv2.Laplacian(g, cv2.CV_32F); on = cv2.resize(m, (256, 256), interpolation=cv2.INTER_NEAREST) > 0; real = np.zeros((256, 256), bool); real[t+2:t+nh-2, l+2:l+nw-2] = True; A, B = on & real, ~on & real; q = lambda z, k, f: float(f(z[k])) if k.sum() > 20 else 0.
    return [c[0], c[1], m[W].mean(), a.max(), (a >= .3*a.max()).sum(), (M[1] > 0)[W].mean(), q(g, A, np.mean), q(g, A, np.std), np.log1p(q(lap, A, np.var)), np.log1p(q(lap, B, np.var)), np.log(size[0]*size[1]), size[0]/size[1]]
idx = np.where(has)[0]; show = np.random.default_rng(2026).permutation(idx)[:24]; t1 = time.time()
with ThreadPoolExecutor(8) as ex:
    for s in range(0, len(idx), 64):
        ii = idx[s:s+64]; R = [(i, r) for i, r in zip(ii, ex.map(load, ii)) if r is not None]; 
        if not R: continue
        M, C_, E_ = (z.numpy() for z in NET(batch([r[0] for _, r in R])))
        for k, (i, r) in enumerate(R):
            PHOTO.loc[i] = measure(*r, M[k], C_[k]); EMB[i] = E_[k]
            if i in show: KEEP[i] = (r[0], r[1], M[k])
seen = PHOTO.pet.notna().values; found = seen & (PHOTO.pet >= .5).values & (PHOTO.blob >= 60).values; isdog = (L.Type == 1).values; says = (PHOTO.dog > .3).values
print(f'{seen.sum():,} first photos read and tested in {time.time()-t1:.0f} s')
# %% [markdown]
# **Compared with what?** The competition data also carries the labels that Google's cloud vision service gave each photo. That is a fair yardstick for "is this a cat or a dog?": a paid service on a data centre against 3 MB on a phone.
# %%
def google(i):                                          # best score of any label that names a dog, and of any that names a cat
    try: a = json.load(open(f'{META}/{L.PetID[i]}-1.json', encoding='utf8')).get('labelAnnotations', [])
    except Exception: return np.nan, np.nan
    s = lambda W: max([x['score'] for x in a if set(x['description'].lower().split()) & W], default=0.)
    return s({'dog','dogs','puppy'}), s({'cat','cats','kitten','kittens'})
with ThreadPoolExecutor(8) as ex: GV = np.array(list(ex.map(google, range(len(L))))) if META else np.full((len(L), 2), np.nan)
gsaw = seen & (np.nanmax(np.nan_to_num(GV), 1) > 0); gright = (GV[:, 0] > GV[:, 1]) == isdog; right = says == isdog; one = (L.Quantity == 1).values
slices = {'All first photos': seen, 'Cats': seen & ~isdog, 'Dogs': seen & isdog, 'One animal in the listing': seen & one, 'Several animals': seen & ~one, 'Animal fills under 15% of the photo': seen & (PHOTO.fills < .15).values, 'Animal fills 15% to 40%': seen & PHOTO.fills.between(.15, .4).values, 'Animal fills over 40%': seen & (PHOTO.fills > .4).values}
pc = lambda a: f'{100*a:.1f}%'; tab1 = pd.DataFrame({k: {'photos': f'{m.sum():,}', 'pet found (phone)': pc(found[m].mean()), 'cat or dog right (phone)': pc(right[m & found].mean()), 'animal named (Google)': pc(gsaw[m].mean()), 'cat or dog right (Google)': pc(gright[m & gsaw].mean())} for k, m in slices.items()}).T
both = found & gsaw; RESULT['photo'] = dict(n=int(seen.sum()), found=float(found[seen].mean()), right=float(right[found].mean()), google_found=float(gsaw[seen].mean()), google_right=float(gright[gsaw].mean()), both_right=float(right[both].mean()), both_google=float(gright[both].mean()), dogs_called_cats=float((~says)[found & isdog].mean()), cats_called_dogs=float(says[found & ~isdog].mean())); tab1
# %%
def cutout(f, box, M):                                  # the pet on packet red, as the site would place it
    a = 1/(1+np.exp(-1.4*cv2.resize(M[0], (256, 256), interpolation=cv2.INTER_LINEAR))); a = np.clip((a-.38)/.3, 0, 1)[..., None]; return (f*a+np.array([200, 30, 50])*(1-a)).astype(np.uint8)
def crop(im, box): t, l, h, w = box; return im[t:t+h, l:l+w]
fig, ax = plt.subplots(4, 12, figsize=(13, 5.2)); [a.axis('off') for a in ax.ravel()]
for k, i in enumerate([i for i in show if i in KEEP][:24]):
    f, b, M = KEEP[i]; r, c = divmod(k, 6); ax[r, 2*c].imshow(crop(f, b)); ax[r, 2*c+1].imshow(crop(cutout(f, b, M) if found[i] else np.full_like(f, 225), b)); ax[r, 2*c+1].set_title(('dog' if says[i] else 'cat')+('' if right[i] else ', wrong') if found[i] else 'no pet found', fontsize=8, fontweight='normal')
fig.suptitle('24 first photos drawn at random (seed 2026), each with its cut-out. None were left out.', x=.01, ha='left', fontsize=11, fontweight='bold'); plt.tight_layout(pad=.3); plt.show()
# %% [markdown]
# Of these 24, one is wrong: a collage of black kittens, taken for a dog. A hand came along with one cut-out and a scrap of chair with another. The table shows the same weak spots across all photos: cats (91.1% right, against 99.1% for dogs), listings with several animals (91.5%), and animals that fill less than 15% of the picture (91.8%).
#
# **Can PetFinder.my's own photos teach it?** The network turns each photo into 272 numbers, and one small read-out turns those into "cat" or "dog". We retrained only that read-out, 273 weights, on the listing photos. As everywhere in this notebook, no rescuer appears in both training and test.
# %%
from sklearn.model_selection import StratifiedGroupKFold; from sklearn.linear_model import LogisticRegression; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline; from sklearn.metrics import roc_auc_score
ok = np.where(found)[0]; new = np.full(len(L), np.nan); teach = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=.02, max_iter=3000))
for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=5).split(ok, isdog[ok], group.values[ok]): new[ok[te]] = teach().fit(EMB[ok[tr]], isdog[ok[tr]]).predict_proba(EMB[ok[te]])[:, 1]
old = PHOTO.dog.values; dogs, cats = found & isdog, found & ~isdog; CUT = float(np.quantile(new[dogs], .005)); at_same = float(np.quantile(new[dogs], (old[dogs] <= .3).mean()))
rows = [{'read-out': n, 'AUC': roc_auc_score(isdog[ok], p[ok]), 'dogs taken for cats': (p[dogs] <= c).mean(), 'cats taken for dogs': (p[cats] > c).mean(), 'right overall': ((p > c) == isdog)[ok].mean()} for n, p, c in (('Before, as first shipped', old, .3), ('Retrained, as many dogs slip through as before', new, at_same), ('Retrained, at most 1 dog in 200 slips through (shipped now)', new, CUT), ('Retrained, equal cut-off of 50%', new, .5))]
rows.append({'read-out': "Google's cloud vision labels, same photos", 'dogs taken for cats': (~(GV[:, 0] > GV[:, 1]))[dogs & gsaw].mean(), 'cats taken for dogs': (GV[:, 0] > GV[:, 1])[cats & gsaw].mean(), 'right overall': gright[found & gsaw].mean()}); RESULT['readout'] = rows
full = teach().fit(EMB[ok], isdog[ok]); sc_, lr_ = full.steps[0][1], full.steps[1][1]; w_ = lr_.coef_[0]/sc_.scale_; HEAD = dict(w=[float(f'{v:.5g}') for v in w_], b=float(lr_.intercept_[0]-(w_*sc_.mean_).sum()), cut=CUT); json.dump(HEAD, open(f'{WORK}/dog_readout.json', 'w')); pd.DataFrame(rows).set_index('read-out').round(4)
# %%
now = new > .5; good = now == isdog; pair = found & gsaw; both_wrong = pair & ~good & ~gright; ours = pair & ~good & gright
display(pd.DataFrame({k: {'photos': f'{(m & pair).sum():,}', 'before': pc(right[m & pair].mean()), 'retrained': pc(good[m & pair].mean()), "Google's labels": pc(gright[m & pair].mean())} for k, m in slices.items()}).T.rename_axis('Cat or dog right'))
RESULT['readout_overall'] = dict(before=float(right[found].mean()), after=float(good[found].mean()), google=float(gright[gsaw].mean()), misfiled=int(both_wrong.sum()), ours_only=int(ours.sum()), pairs=int(pair.sum()))
def pad(im): h, w = im.shape[:2]; s = max(h, w); o = np.full((s, s, 3), 255, np.uint8); o[(s-h)//2:(s-h)//2+h, (s-w)//2:(s-w)//2+w] = im; return o
fig, ax = plt.subplots(2, 8, figsize=(13, 4.7)); [a.axis('off') for a in ax.ravel()]
for r, (m, name) in enumerate(((ours, 'Our mistakes: the listing and Google agree, our model does not'), (both_wrong, 'Probably filed under the wrong kind: our model and Google agree, the listing does not'))):
    ii = np.where(m)[0]; ii = ii[np.argsort(-np.abs(new[ii]-.5))][:8]; fig.text(.008, .955-.495*r, name, fontsize=11, fontweight='bold')
    for a, i in zip(ax[r], ii): f, b, _ = load(i); a.imshow(pad(crop(f, b))); a.set_title(f"listed as {'dog' if isdog[i] else 'cat'}\nwe say {'dog' if now[i] else 'cat'}", fontsize=9, fontweight='normal')
fig.subplots_adjust(left=.008, right=.995, top=.84, bottom=.01, hspace=.42, wspace=.06); plt.show(); print(f'{ours.sum()} photos of the first sort and {both_wrong.sum()} of the second, out of {pair.sum():,}')
# %% [markdown]
# Yes. At the same share of dogs taken for cats (0.9%), cats taken for dogs fall from 8.9% to 3.7%, and the AUC rises from 0.9958 to 0.9980. With a cut-off of 50%, 98.1% are right. The site uses the retrained read-out in two ways: at 50% when it fills in a rescuer's form, and at a stricter cut-off for Raya packets, where at most 1 dog in 200 may slip through and about 6 in 100 cats are questioned.
#
# The lower row is a by-product that PetFinder.my could use: 58 listings where our model and Google agree that the animal is not the kind it is filed under. In most of the eight shown, the photo plainly shows the other kind. The page for rescuers now compares the photo with the form, on the phone, and asks.
#
# **How clean are the outlines?** Listing photos have no hand-drawn outlines, so that part was measured on photos that do: 1,200 held-out studio-like pet photos and 254 busy everyday scenes. The table is read from the evaluation run stored with the model (training and test code: `ml/` in the repository). The other tools were not trained for pets, so this shows what the task needs, not that they are poor tools.
# %%
E = json.load(open(find('pawcut_eval.json'))); S = E['cutout']; nm = {'pawcut':'AngPaw model (all photos)','pawcut_same_400':'AngPaw model (same photos as the tools below)','grabcut':'GrabCut, a classic method (400)','voc_mobilenet':'Off-the-shelf MobileNet segmenter, 12 MB (400)', 'u2netp':'U2-Net small, a general background remover (400)','ellipse':'An ellipse in the middle'}
v = lambda x: x['iou'] if isinstance(x, dict) else x; display(pd.DataFrame({'Overlap with the true outline, pet photos (Oxford test)': {nm[k]: v(S['oxford'][k]) for k in nm}, 'busy everyday scenes (COCO val)': {nm[k]: v(S['coco'][k]) for k in nm}}).round(3))
print('Weakest cases:'); display(pd.DataFrame({s: {k: f"{x['iou']} (n={x['n']})" for k, x in S[s]['slices'].items()} for s in S})); print('Is there a pet:', {k: E['is_pet'][k] for k in ('auc','pets_accepted','no_pet_rejected')})
# %% [markdown]
# ## 2. What should we suggest?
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
# ## 3. Which animals should be dealt?
#
# **Answer.** Those likely to wait longest, but only gently favoured. On rescuers it has not seen, the model ranks a long wait above a short one 74.6% of the time (age alone: 63.6%). Dealt by the site's rule, 39.7% of the cards go to animals that really did wait more than 100 days, against 28.0% by chance, and even the least favoured animal keeps a third of an even chance.
#
# The target is "still waiting after 100 days", from the competition's own listings. Every score below comes from five folds in which no rescuer appears in both training and test, because the same rescuer writes similar listings.
# %%
import lightgbm as lgb
from sklearn.model_selection import StratifiedGroupKFold; from sklearn.linear_model import LogisticRegression; from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline; from sklearn.decomposition import PCA, TruncatedSVD; from sklearn.feature_extraction.text import TfidfVectorizer
y = late; FIELDS = ['dog','age','female','size','fur','jab','neutered','unwell','fee','mixed','many','photos','words']
X = pd.DataFrame(dict(dog=isdog.astype(int), age=L.Age.clip(upper=180), female=(L.Gender==2).astype(int), size=L.MaturitySize, fur=L.FurLength, jab=L.Vaccinated.map(yes), neutered=L.Sterilized.map(yes), unwell=(L.Health>1).astype(int), fee=L.Fee, mixed=L.Breed1.isin([307,264,265,266]).astype(int), many=L.Quantity.clip(upper=20), photos=L.PhotoAmt, words=L.words)).fillna(0).astype(float)[FIELDS]
logs = lambda X: X.assign(baby=(X.age<=3).astype(int), **{c: np.log1p(X[c]) for c in ('age','fee','many','photos','words')}); XL = logs(X)
more = pd.DataFrame(dict(dewormed=L.Dewormed.map(yes), video=(L.VideoAmt>0).astype(int), named=L.Name.notna().astype(int), colours=(L.Color2>0).astype(int)+(L.Color3>0).astype(int), breed=L.Breed1, state=L.State, free=(L.Fee==0).astype(int)))
BASE = dict(min_child_samples=60, subsample=.8, subsample_freq=1, colsample_bytree=.8, reg_lambda=5, verbose=-1, random_state=1, n_estimators=120, learning_rate=.07, num_leaves=15)
only_help = [0]*11+[-1,-1]                              # the shipped model: more photos or a longer story may only shorten the predicted wait
trees = lambda **k: lgb.LGBMClassifier(**{**BASE, **k}); lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)); folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=5).split(X, y, group))
def even(X): return X.assign(photos=4., words=50., fee=0., many=1.)   # one animal, and the same quality of listing for everyone
def score(make, Z, test=None):
    p = np.zeros(len(y))
    for tr, te in folds: p[te] = make().fit(Z.iloc[tr], y[tr]).predict_proba((Z if test is None else test).iloc[te])[:,1]
    return p
P = {'Same chance for all': np.concatenate([[y[tr].mean()]*len(te) for tr, te in folds])[np.argsort(np.concatenate([te for _, te in folds]))], 'Age only': score(lr, XL[['age','baby','dog']]), 'Logistic regression, 13 fields': score(lr, XL), 'Logistic regression, listing quality evened out': score(lr, XL, logs(even(X))), 'Trees, 13 fields': score(trees, X), 'Trees, 13 fields, photos and story may only help (shipped)': score(lambda: trees(monotone_constraints=only_help), X), 'Shipped model, listing quality evened out (used for dealing)': score(lambda: trees(monotone_constraints=only_help), X, even(X))}
def row(p): return dict(AUC=roc_auc_score(y, p), average_precision=average_precision_score(y, p), Brier=brier_score_loss(y, p))
tab = pd.DataFrame({k: row(p) for k, p in P.items()}).T.round(4); SHIP, DEAL = P['Trees, 13 fields, photos and story may only help (shipped)'], P['Shipped model, listing quality evened out (used for dealing)']; RESULT['listings'] = len(L); RESULT['wait'] = tab.to_dict('index'); tab
# %% [markdown]
# **Why even out listing quality?** The model learns that thin listings wait longer. If that raised an animal's chance of being dealt, a rescuer could earn more by removing photos. So for dealing, every listing is scored as if it had four photos, a 50-word story and no fee. The number of photos and the length of the story are used only to give rescuers advice.
#
# **Would more inputs help?** We tried the photo itself (12 measurements, then the 272 numbers from the model in section 1), the words of the story, and seven more listing fields.
# %%
PH = PHOTO.fillna(-1); txt = L.Description.fillna('')
def wide(photo=None, deep=False, text=False, extra=False):
    p = np.zeros(len(y))
    for tr, te in folds:
        Z = [X.values]+([more.values] if extra else [])+([PH[photo].values] if photo else [])
        if deep: q = PCA(24, random_state=0).fit(EMB[tr]); Z.append(q.transform(EMB))
        if text: tv = TfidfVectorizer(min_df=5, ngram_range=(1, 2), sublinear_tf=True, max_features=30000).fit(txt.iloc[tr]); sv = TruncatedSVD(32, random_state=0).fit(tv.transform(txt.iloc[tr])); Z.append(sv.transform(tv.transform(txt)))
        Z = np.hstack(Z); p[te] = trees().fit(Z[tr], y[tr]).predict_proba(Z[te])[:,1]
    return p
rest = [c for c in PH if c != 'pixels']; G = {'13 fields': P['Trees, 13 fields'], '+ how many pixels the photo has': wide(photo=['pixels']), '+ the 11 other photo measurements': wide(photo=rest), '+ what the photo model sees (24 components)': wide(deep=True), '+ words of the story (32 components)': wide(text=True), '+ 7 more listing fields': wide(extra=True), '+ all of them': wide(list(PH), True, True, True)}
code = group.astype('category').cat.codes.values; members = [np.where(code == g)[0] for g in range(code.max()+1)]; r_ = np.random.default_rng(3); draws = [np.concatenate([members[g] for g in r_.integers(0, len(members), len(members))]) for _ in range(200)]   # resample rescuers, not listings
def gain(p, q): d_ = [roc_auc_score(y[b], p[b])-roc_auc_score(y[b], q[b]) for b in draws]; return '{:+.3f} [{:+.3f}, {:+.3f}]'.format(roc_auc_score(y, p)-roc_auc_score(y, q), *np.percentile(d_, [2.5, 97.5]))
abl = pd.DataFrame({k: {'AUC': round(roc_auc_score(y, p), 4), 'Gain over 13 fields (95% interval)': '' if k == '13 fields' else gain(p, G['13 fields'])} for k, p in G.items()}).T; RESULT['extra_inputs'] = abl.to_dict('index'); abl
# %% [markdown]
# Everything together adds about 0.02 to the AUC, and close to half of that comes from one odd signal: how many pixels the photo has. A sharper camera says more about the rescuer than about the animal, so dealing by it would make animals pay for their rescuer's phone. The look of the photo adds little beyond that, the words of the story add nothing, and seven more fields add 0.004. We kept the 13 fields that any rescuer can fill in. They fit in 32 KB, run in a browser, and can be explained on the page.
# %%
def groups(p): 
    seg = {'cats': ~isdog, 'dogs': isdog, '3 months or younger': (L.Age<=3).values, 'over 2 years': (L.Age>24).values, 'no photo': (L.PhotoAmt==0).values, '1 or 2 photos': L.PhotoAmt.between(1,2).values, '5 or more photos': (L.PhotoAmt>=5).values, 'unwell or injured': (L.Health>1).values}
    return pd.DataFrame({k: dict(n=int(m.sum()), auc=roc_auc_score(y[m], p[m])) for k, m in seg.items()}).T
q = pd.qcut(SHIP, 10, labels=False, duplicates='drop'); cal = pd.DataFrame(dict(predicted=SHIP, happened=y, q=q)).groupby('q').mean(); s = groups(SHIP); RESULT['calibration_worst_gap'] = float((cal.predicted-cal.happened).abs().max())
fig, ax = plt.subplots(1, 2, figsize=(9, 3.2)); ax[0].plot([0,.8],[0,.8], color=SOFT, lw=1); ax[0].plot(cal.predicted, cal.happened, 'o-', color=GREEN, lw=2, ms=6); ax[0].set(title='When it says 50%, do half of them wait?', xlabel='Predicted chance of waiting over 100 days', ylabel='Share that did')
ax[1].barh(s.index, s.auc, color=GREEN, height=.6); ax[1].axvline(.5, color=INK, lw=1); [ax[1].text(v+.01, i, f'{v:.2f}  (n={int(n):,})', va='center') for i, (v, n) in enumerate(zip(s.auc, s.n))]; ax[1].set(title='AUC by group (0.5 is a coin toss)', xlim=(0,1.05)); ax[1].invert_yaxis(); plt.tight_layout(); plt.show()
# %% [markdown]
# **What does the score change for the animals?** This is the question that matters. We replay the deal with held-out listings: 60 animals on the table, three cards per friend, and then look at what really happened to the animals on those cards. The one free choice is how hard the score should push. We set it with a simple rule, chosen on the small public petfinder-mini sample before we looked at this data: push as hard as possible while even the least favoured animal keeps a third of an even chance.
# %%
from numba import njit
@njit(cache=False)
def replay(P, Y, s, hands, seed, pool=60, explore=.2):
    np.random.seed(seed); n = len(P); hit = 0; low = 0.; w = np.empty(pool)
    for t in range(hands):
        ix = np.random.choice(n, pool)
        for i in range(pool): w[i] = np.exp(s*(P[ix[i]]-.3)+np.random.random())     # the second part: how empty its goal is
        p = (1-explore)*w/w.sum()+explore/pool; low += p.min()*pool; used = np.zeros(pool, np.bool_)
        for c in range(3):
            m = 0.; last = 0
            for i in range(pool):
                if not used[i]: m += p[i]
            r = np.random.random()*m
            for i in range(pool):
                if not used[i]:
                    last = i; r -= p[i]
                    if r <= 0: break
            used[last] = True; hit += Y[ix[last]]
    return hit/(3*hands), low/hands
PUSH = np.arange(0, 8.01, .5); C_lines = {'Shipped rule': DEAL, 'Logistic regression': P['Logistic regression, listing quality evened out'], 'Age only': P['Age only']}; H = 150_000; curve = {k: np.array([replay(p, y, s, H, 7) for s in PUSH]) for k, p in C_lines.items()}
ok = [s for s, (h_, l_) in zip(PUSH, curve['Shipped rule']) if l_ >= 1/3]; STRENGTH = float(max(ok)); at = int(np.where(PUSH == STRENGTH)[0][0]); RESULT['deal'] = dict(strength=STRENGTH, by_chance=float(y.mean()), shipped=float(curve['Shipped rule'][at, 0]), least=float(curve['Shipped rule'][at, 1]), age_only=float(curve['Age only'][at, 0]), logistic=float(curve['Logistic regression'][at, 0]), before=float(np.interp(1.6, PUSH, curve['Shipped rule'][:, 0])))
fig, ax = plt.subplots(1, 2, figsize=(9.6, 3.2)); [ax[0].plot(PUSH, 100*c_[:, 0], color=col, lw=2.4 if k == 'Shipped rule' else 1.6) for (k, c_), col in zip(curve.items(), (GREEN, GOLD, SOFT))]; [ax[0].text(8.1, 100*c_[-1, 0]+up, k, va='center', fontsize=9) for (k, c_), up in zip(curve.items(), (.8, -.8, 0))]
ax[0].axhline(100*y.mean(), color=INK, lw=1, ls=':'); ax[0].text(8, 100*y.mean()+.35, 'dealing by pure chance', fontsize=9, ha='right'); ax[0].plot(STRENGTH, 100*curve['Shipped rule'][at, 0], 'o', color=GREEN, ms=9); ax[0].set(title='Cards that go to animals\nwho really waited over 100 days (%)', xlabel='How hard the score pushes', xlim=(0, 8)); ax[1].plot(PUSH, curve['Shipped rule'][:, 1], color=GREEN, lw=2.4); ax[1].axhline(1/3, color=INK, lw=1, ls=':'); ax[1].plot(STRENGTH, curve['Shipped rule'][at, 1], 'o', color=GREEN, ms=9); ax[1].set(title='Chance left to the least favoured animal\n(1 = an even chance)', xlabel='How hard the score pushes', ylim=(0, 1)); plt.tight_layout(w_pad=6); plt.show(); print(RESULT['deal'])
# %% [markdown]
# At the chosen push (5.5), 39.7% of the cards go to animals that waited more than 100 days: four cards in ten, where chance gives fewer than three. Dealing by age alone gives 32.1%. Our first version pushed at 1.6, which gives 31.1%, so this replay changed the site. The price is on the right: the least favoured animal keeps 0.35 of an even chance. A logistic regression with the same evening-out reaches 37.2%, so most of the benefit would survive with a simpler model.
#
# **The same model on the live site.** The page for rescuers runs these trees in the browser, so a judge can type in a new animal and watch the estimate move. The next cell trains on every listing, writes the file the site loads, and checks that a plain reading of that file gives the same answers as LightGBM.
# %%
final = trees(monotone_constraints=only_help).fit(X, y)
def plain(m):
    out = []
    for t in m.booster_.dump_model()['tree_info']:
        f, th, lo, hi, leaf = [], [], [], [], []
        def walk(n):
            if 'leaf_value' in n: leaf.append(round(n['leaf_value'], 4)); return -len(leaf)          # leaf k is written as -(k+1)
            i = len(f); f.append(n['split_feature']); th.append(int(np.floor(n['threshold']))); lo.append(0); hi.append(0); lo[i] = walk(n['left_child']); hi[i] = walk(n['right_child']); return i
        walk(t['tree_structure']); out.append([f, th, lo, hi, leaf])
    return out
TREES = plain(final); typical = {c: float(X[c].median()) for c in FIELDS}; blob = json.dumps(dict(fields=FIELDS, average=round(float(y.mean()), 4), typical=typical, strength=STRENGTH, trees=TREES), separators=(',', ':')); open(f'{WORK}/wait_model.json', 'w').write(blob)
def read_plain(row):
    s = 0.
    for f, th, lo, hi, leaf in TREES:
        i = 0
        while i >= 0: i = lo[i] if row[f[i]] <= th[i] else hi[i]
        s += leaf[-i-1]
    return 1/(1+np.exp(-s))
some = X.sample(1500, random_state=1); gap = np.abs(np.array([read_plain(r) for r in some.values])-final.predict_proba(some)[:, 1]).max(); RESULT['export'] = dict(bytes=len(blob), sha256=hashlib.sha256(blob.encode()).hexdigest()[:16], largest_gap=float(gap)); print(RESULT['export'])
# %% [markdown]
# The 18 fictional animals in the demo get their score from it too:
# %%
A = pd.DataFrame(json.load(open(find('demo_animals.json')))); need_ = lambda *k: np.where(A.need.isin(k), -1., 1.); demoX = pd.DataFrame(dict(dog=(A.sp=='dog')*1., age=A.months*1., female=(A.sex=='female')*1., size=2., fur=1., jab=need_('jab','both'), neutered=need_('neuter','both'), unwell=A.unwell*1., fee=0., mixed=1., many=1., photos=4., words=50.))[FIELDS]
A['wait'] = final.predict_proba(demoX)[:, 1].round(3); RESULT['demo_wait'] = dict(zip(A.id, A.wait.astype(float))); A[['id','sp','months','need','wait']].sort_values('wait', ascending=False).reset_index(drop=True).T
# %% [markdown]
# **How it is used, and how it is not.** The score only changes how often an animal is dealt. It never hides an animal and never changes a goal, and one card in five is dealt by pure chance. The label is old (the listings come from an earlier competition), and "still waiting" also covers listings that were abandoned. The advice about photos and stories describes a pattern in past listings; nobody ran an experiment on it.
# %% [markdown]
# ## 4. Can a cheat steer a sponsor's money?
#
# **Answer.** Only in part. Because every hand is random, a cheat's helpers can steer about 11% of what they open to him, instead of all of it. If he lists only animals that the score favours it is about 27%, which is the price of dealing by need. When helpers make up 40% of a drop, the pattern is typically found after 200 to 500 opens. At 20% it takes 800 to 1,100 opens, and an ordinary cheat still escapes in about a third of the runs. At 10% it is usually missed, and the loss is then 1% to 3% of the drop. At most 0.5% of honest rescuers are held for a check by mistake.
#
# This is an independent Python version of the rules in the site's `core.js`; the two should agree. Waiting scores are drawn from section 3.
# %%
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
def world(seed, fraud, opens, allow, scores, push, sly):
    np.random.seed(seed); nR, per = 30, 2; n = nR*per; resc = np.arange(n)//per; spec = (np.random.random(n)<.5).astype(np.int64); wait = np.random.choice(scores, n); charm = .55*np.random.randn(n)
    if sly: wait[:per] = np.sort(scores)[int(.95*len(scores))]                 # a cheat who lists only animals that the score favours
    w = np.exp(push*(wait-.3)+.8); est, cnt = np.zeros(n), np.zeros(n); pos = np.array([.08,0.,-.08])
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
rows = []; SC = np.sort(DEAL)
for name, sly in (('Cheat with ordinary animals', False), ('Cheat who lists only animals the score favours', True)):
    for f in (.1,.2,.4) if sly else (0,.1,.2,.4):
        R = np.array([world(s, f, 3000, .15, SC, STRENGTH, sly) for s in range(150)]); c = R[:,0][R[:,0]>0]; rows.append({'Case': 'Nobody cheats' if f==0 else name, 'Helpers among openers': f'{f:.0%}', 'Caught within 3,000 opens': '' if f==0 else f'{len(c)/150:.0%}', 'Typical opens until caught': '' if f==0 or len(c)==0 else int(np.median(c)), 'Honest rescuers held': f'{R[:,1].sum()/150/(29 if f else 30):.2%}', 'Share the helpers could steer': '' if f==0 else f'{R[:,2].mean():.1%}'})
RESULT['steering'] = rows; pd.DataFrame(rows).set_index(['Case','Helpers among openers'])
# %% [markdown]
# **What we changed after testing.** The first version learned each animal's charm from every open, including the cheating. It then expected the cheat's animal to be picked and flagged almost nothing. Learning only from family packets fixed that, because nobody gains by cheating with their own family's packet.
#
# **Limits.** Simulated people and simulated cheats. A cheat who works slowly across many drops would take longer to see. A held rescuer is always checked by a person and nothing is taken away.
# %% [markdown]
# ## 5. What could a month bring in?
#
# **Answer.** About RM 331 for the animals and RM 34 for PetFinder.my per 1,000 active users, but the range is wide: RM 142 to 684 and RM 15 to 68.
#
# Money comes from four places: people who fill packets, their friends who add a little, sponsors, and owners who buy the print-at-home file of their own packet (RM 10: half to an animal, half to PetFinder.my less the bank fee). The models run on visitors' phones, and one packet opened by five friends takes 23 requests, 1,177 row reads and 153 row writes on Cloudflare's runtime, so the free plan carries about 650 packets a day and running costs are close to zero. The range is wide because nobody has measured the most important number yet: how many people send a packet.
# %%
r = np.random.default_rng(12); N = 200_000; tri = lambda a,m,b: r.triangular(a,m,b,N); lu = lambda a,b: np.exp(r.uniform(np.log(a),np.log(b),N))
send, amt, friends, opn, top, topamt, chain = lu(.003,.02), tri(10,20,40), tri(3,5,8), tri(.4,.6,.85), tri(.01,.03,.08), tri(5,7,12), tri(.005,.02,.05); drop = lu(.05,.5)*tri(.3,.5,1.); keep = tri(.45,.54,.62); paper = tri(.02,.08,.2)
packs = 1000*send/(1-np.minimum(.8, friends*opn*chain)); opens = packs*friends*opn; paid, tops, spons, prints = packs*amt, opens*top*topamt, 1000*drop, packs*paper; fee = .012*((paid+tops)*(1+.15*keep)+1.15*spons+10*prints); animals = paid+tops+spons+5*prints; plat = .15*keep*(paid+tops)+.15*spons+5*prints-fee
eco = pd.DataFrame({k: np.percentile(v,[5,50,95]) for k, v in {'Packets filled':packs,'People who meet a rescue for free':opens,'To the animals (RM)':animals,'  from packet senders':paid,'  from sponsors':spons,'  from friends adding their own':tops,'  from print-at-home files':5*prints,'To PetFinder.my after bank fees (RM)':plat,'Bank fees (RM)':fee}.items()}, index=['low (5%)','middle','high (95%)']).T.round(1); RESULT['month_per_1000_users'] = {k: eco.loc[k].tolist() for k in eco.index}; eco
# %%
rk = lambda v: np.argsort(np.argsort(v)); dr = pd.Series({k: np.corrcoef(rk(v), rk(animals))[0,1] for k, v in {'Share of users who fill a packet':send,'Money from sponsors':drop,'Size of a packet':amt,'Friends who send one on':chain,'Friends per packet':friends}.items()}).sort_values(); fig, ax = plt.subplots(figsize=(7,2.4)); ax.barh(dr.index, dr, color=GREEN, height=.55); [ax.text(v+.01, i, f'{v:.2f}', va='center') for i, v in enumerate(dr)]; ax.set(title='What the estimate depends on most', xlabel='Rank correlation with money for the animals', xlim=(0,1)); plt.tight_layout(); plt.show()
# %% [markdown]
# Assumptions, and where they come from:
#
# | Assumption (per month) | Range | Basis |
# |---|---|---|
# | Active users who fill a packet | 0.3% to 2% | a guess; a pilot has to measure it |
# | Packet | RM 10 to 40 for 3 to 8 friends | RM 10 to 30 is a common ang pow for a child in 2026 (malaysiajourneys.com) |
# | Friends who open it | 40% to 85% | a guess |
# | Openers who add RM 5 to 12 | 1% to 8% | a guess |
# | Sponsors | 5% to 50% of users open a share worth RM 0.30 to 1 | one click on a Facebook ad costs RM 0.50 to 3.00 in Malaysia (fixgure.com.my, zenweb.my, 2026) |
# | Senders who also buy the print file at RM 10 | 2% to 20% | a guess; ten custom packets from a print shop cost RM 17.60 and take five working days (azeprint.com, 2026) |
# | Keep the suggested 15% | 45% to 62% | 54% in the experiment in section 2 |
# | Bank fee | 1.2% | DuitNow QR at HitPay's published price |
# %%
json.dump(RESULT, open(f'{WORK}/angpaw_results.json','w'), indent=1, default=float)
for f in ('wait_model.json', 'dog_readout.json', 'angpaw_results.json'): print(f, os.path.getsize(f'{WORK}/{f}'), 'bytes, SHA-256', hashlib.sha256(open(f'{WORK}/{f}', 'rb').read()).hexdigest()[:16])
print(f'Finished in {time.time()-T0:.0f} seconds')
