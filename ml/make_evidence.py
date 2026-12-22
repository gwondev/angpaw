"""Copies the notebook's results into the site, so both always show the same numbers: python3 make_evidence.py angpaw_results.json wait_model.json"""
import json, sys, shutil, os, re
R = json.load(open(sys.argv[1])); A = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'app'); E = json.load(open(A+'/src/evidence.json')); pc = lambda v, d=0: f'{100*v:.{d}f}%'
p, w, d = R['photo'], R['wait'], R['deal']; ship = w['Trees, 13 fields, photos and story may only help (shipped)']; deal = w['Shipped model, listing quality evened out (used for dealing)']
o, strict = R['readout_overall'], next(r for r in R['readout'] if 'shipped now' in r['read-out'])
E['photo'] = dict(n=p['n'], found=pc(p['found'], 1), before=pc(o['before'], 1), after=pc(o['after'], 1), gFound=pc(p['google_found'], 1), gRight=pc(o['google'], 1), asked=round(100*strict['cats taken for dogs']), misfiled=o['misfiled'])
n = sum(found for found in [round(p['n']*p['found'])]); ci = lambda q, n: dict(v=round(100*q, 1), lo=round(100*(q-1.96*(q*(1-q)/n)**.5), 1), hi=round(100*(q+1.96*(q*(1-q)/n)**.5), 1))
E['photo']['bars'] = [dict(k='Before', soft=1, **ci(1-o['before'], n)), dict(k='Retrained', **ci(1-o['after'], n)), dict(k='Google', soft=1, **ci(1-o['google'], round(p['n']*p['google_found'])))]
E['wait'] = dict(n=R['listings'], auc=pc(ship['AUC']), age=pc(w['Age only']['AUC']), dealing=pc(deal['AUC'])); E['deal'] = dict(shipped=pc(d['shipped']), chance=pc(d['by_chance']), bars=[dict(k='Pure chance', v=round(100*d['by_chance']), soft=1), dict(k='Age only', v=round(100*d['age_only']), soft=1), dict(k='AngPaw', v=round(100*d['shipped']))])
S = {(r['Case'], r['Helpers among openers']): r for r in R['steering']}; o, s = 'Cheat with ordinary animals', 'Cheat who lists only animals the score favours'
E['steer'] = dict(dealt=S[o, '20%']['Share the helpers could steer'], sly=S[s, '20%']['Share the helpers could steer'], text=f"Someone who lists only animals the score favours could steer {round(float(S[s,'20%']['Share the helpers could steer'][:-1]))}%. When helpers make up 40% of a drop, the pattern is caught after about {S[o,'40%']['Typical opens until caught']} opens. At 10% it usually is not, and the loss is then 1% to 3% of the drop.")
r0 = lambda t: f'{round(float(t[:-1]))}%'
E['steer']['bars'] = [dict(k='Free choice', v=100, soft=1, pc=1), dict(k='AngPaw', v=round(float(E['steer']['dealt'][:-1])), pc=1), dict(k='A careful cheat', v=round(float(E['steer']['sly'][:-1])), pc=1)]
E['steer'].update(dealt=r0(E['steer']['dealt']), sly=r0(E['steer']['sly']))
E['pay'] = [[re.sub(r'RM (?=\d)', 'RM\u00a0', x) for x in row] for row in E['pay']]
json.dump(E, open(A+'/src/evidence.json', 'w'), ensure_ascii=False); D = json.load(open(A+'/public/demo.json')); D['wait'] = R['demo_wait']; json.dump(D, open(A+'/public/demo.json', 'w')); shutil.copy(sys.argv[2], A+'/src/wait_model.json'); print(json.dumps({k: E[k] for k in ('photo', 'wait', 'deal', 'steer')}, indent=1), 'strength', json.load(open(sys.argv[2]))['strength'])
