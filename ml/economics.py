"""Monthly money per 1,000 active users, with every assumption as a range. Nothing here is measured with Malaysian donors."""
import os; ROOT=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np,json
r=np.random.default_rng(12); N=200000
tri=lambda a,m,b:r.triangular(a,m,b,N); lu=lambda a,b:np.exp(r.uniform(np.log(a),np.log(b),N))
send=lu(.003,.02)                 # share of active users who fill a packet in a month
amt=tri(10,20,40); friends=tri(3,5,8); opn=tri(.4,.6,.85)
top=tri(.01,.03,.08); topamt=tri(5,7,12)
chain=tri(.005,.02,.05)           # an opener who then fills their own packet
drop=lu(.05,.5)*tri(.3,.5,1.0)    # sponsor: share of users who open a drop in a month x RM per checked open
tipkeep=tri(.45,.54,.62)          # people who keep a suggested share (54% in the experiment at 15%)
packets=1000*send/(1-np.minimum(.8,friends*opn*chain)); opens=packets*friends*opn
paid=packets*amt; tops=opens*top*topamt; spons=1000*drop
fee=.012*(paid*(1+.15*tipkeep)+tops*(1+.15*tipkeep)+spons*1.15)
tip=.15*tipkeep*(paid+tops)+.15*spons; animals=paid+tops+spons; plat=tip-fee
q=lambda x:[round(float(v),1) for v in np.percentile(x,[5,50,95])]
sep=opens*np.maximum(1.0,0)      # what the same giving would cost as separate card payments (RM 1 fixed each)
R=dict(per_1000_users=dict(packets=q(packets),people_who_open=q(opens),to_animals_rm=q(animals),from_senders_rm=q(paid),from_topups_rm=q(tops),from_sponsors_rm=q(spons),to_platform_after_fees_rm=q(plat),bank_fees_rm=q(fee)),
 p_animals_over_100=round(float((animals>100).mean()),3),
 drivers={k:round(float(np.corrcoef(np.argsort(np.argsort(v)),np.argsort(np.argsort(animals)))[0,1]),2) for k,v in dict(send_rate=send,packet_amount=amt,sponsor=drop,chain=chain,friends=friends).items()},
 fee_example=dict(one_packet_rm20=dict(duitnow=.28,card=round(1+.012*23,2),fpx=2.50),five_gifts_of_rm4=dict(duitnow=round(5*.012*4.6,2),card=round(5*(1+.012*4.6),2),fpx=12.50)))
json.dump(R,open(ROOT+'/ml/out/economics.json','w'),indent=1); print(json.dumps(R,indent=1))
