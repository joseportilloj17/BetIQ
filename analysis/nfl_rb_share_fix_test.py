"""RB carry-share fix test (2026-12-28). Production-faithful: pre-kick depth chart + nflverse injury report (Out/Doubtful excluded) + recent carriers; team RB carries = actual (isolates share method).
M0 current (EWMA share, renormalised) · M1 small-n shrink to rank prior (k=3) · M2 M1 + P(play|Q)=0.51 (RB 2025) · M3 lead-back-conditioned.
Result: M0 best overall MAE 2.552 vs 2.603/2.582/2.601; predicted-lead bias M0 +0.58. All fixes NULL.
Run: cd backend && PYTHONPATH=. python ../analysis/nfl_rb_share_fix_test.py"""
import nfl_sched  # patches import_schedules
import numpy as np, pandas as pd, nfl_rush_model as nr
from nfl_rush_model import _norm
U="https://github.com/nflverse/nflverse-data/releases/download/injuries/injuries_%d.parquet"
P = nr._ensure()["P"].copy(); P = P[P.position.isin(["RB","FB"])]; P["o"]=P.season*100+P.week
sched = __import__("nfl_data_py").import_schedules([2025,2026])
ALPHA=0.3; PRI=[0.66,0.27,0.07,0.03]
def ewma(v):
    if not len(v): return None
    w=(1-ALPHA)**np.arange(len(v))[::-1]; return float(np.dot(w,v)/w.sum())
# P(play | Questionable) for RBs, measured on 2025
inj25=pd.read_parquet(U%2025); q25=inj25[(inj25.position=="RB")&(inj25.report_status=="Questionable")]
pl=set(zip(P[(P.season==2025)&(P.offense_snaps>0)].nk, P[(P.season==2025)].week)) if False else set(zip(P[(P.season==2025)&(P.offense_snaps>0)].nk, P[(P.season==2025)&(P.offense_snaps>0)].week))
pq=np.mean([( _norm(n), w) in pl for n,w in zip(q25.full_name,q25.week)])
print("P(play|Q) RB 2025:", round(pq,3), "n", len(q25))
inj=pd.read_parquet(U%2026); dep=pd.read_parquet("../data/nfl_rush/depth_2026.parquet"); dep["dt"]=pd.to_datetime(dep.dt,utc=True)
dep=dep[dep.pos_abb=="RB"]
rows=[]
for _,g in sched[(sched.season==2026)&(sched.week.between(2,15))&(sched.game_type=="REG")].iterrows():
    ko=pd.Timestamp(f"{g.gameday} 08:00", tz="UTC")
    for team in (g.home_team,g.away_team):
        o=2026*100+g.week
        gp=P[(P.game_id==g.game_id)&(P.team==team)]
        if gp.empty: continue
        tc=gp.team_car.iloc[0]
        d=dep[(dep.team==team)&(dep.dt<ko)]
        if d.empty: continue
        d=d[d.dt==d.dt.max()].sort_values("pos_rank").drop_duplicates("player_name")
        ij=inj[(inj.team==team)&(inj.week==g.week)]; st={_norm(n):s for n,s in zip(ij.full_name,ij.report_status)}
        listed=[_norm(n) for n in d.player_name if st.get(_norm(n)) not in ("Out","Doubtful")]
        hist=P[(P.team==team)&(P.o<o)&(P.o>=o-100)]
        last3=sorted(hist.o.unique())[-3:]
        rc=hist[hist.o.isin(last3)].groupby("nk").car.sum()
        for nk,c in rc.items():
            if c>0 and nk not in listed and st.get(nk) not in ("Out","Doubtful"): listed.append(nk)
        games=[gg.set_index("nk") for _,gg in sorted(hist.groupby("o"))][-12:]
        A={nk:(ewma([gg.share.get(nk,0.0) for gg in games]) if (hist.nk==nk).any() else None) for nk in listed}
        n={nk:int((hist.nk==nk).sum()) for nk in listed}
        order=sorted(listed,key=lambda k:-(A[k] if A[k] is not None else -1))
        out={}
        for k in listed:
            rp=PRI[min(order.index(k),3)]
            out[("M0",k)]=A[k] if A[k] is not None else rp
            sh=((n[k]*A[k]+3*rp)/(n[k]+3)) if A[k] is not None else rp
            out[("M1",k)]=sh
            out[("M2",k)]=sh*(pq if st.get(k)=="Questionable" else 1.0)
        lead=order[0] if order and A[order[0]] is not None else None
        for k in listed:
            rp=PRI[min(order.index(k),3)]
            if lead is None or A[k] is None:
                out[("M3",k)]=out[("M0",k)]; continue
            if k==lead:
                v=[gg.share.get(k,0.0) for gg in games if gg.offense_snaps.get(k,0)>0]
            else:
                v=[gg.share.get(k,0.0) for gg in games if gg.offense_snaps.get(lead,0)>0]
            out[("M3",k)]=ewma(v) if v else rp
        actual=gp.set_index("nk").car
        for m in ("M0","M1","M2","M3"):
            tot=sum(v for (mm,k),v in out.items() if mm==m) or 1
            keys=set(listed)|set(actual[actual>0].index)
            for k in keys:
                pred=out.get((m,k),0.0)/tot*tc
                rows.append({"m":m,"game":g.game_id,"team":team,"k":k,"pred":pred,"act":float(actual.get(k,0.0)),"q":st.get(k)=="Questionable"})
R=pd.DataFrame(rows); R["ae"]=(R.pred-R.act).abs(); R["e"]=R.pred-R.act
R["top"]=R.groupby(["m","game","team"]).act.rank(ascending=False,method="first")==1
print(R.groupby("m").ae.mean().round(3).to_dict(), "rows", len(R)//4)
print("actual lead back bias:", R[R.top].groupby("m").e.mean().round(2).to_dict(), "MAE", R[R.top].groupby("m").ae.mean().round(2).to_dict())
for m in ("M1","M2","M3"):
    a=R[R.m=="M0"].groupby(["game","team"]).ae.sum(); b=R[R.m==m].groupby(["game","team"]).ae.sum(); dd=(b-a).groupby(level=0).sum()
    bs=[dd.sample(len(dd),replace=True,random_state=i).mean() for i in range(1000)]
    print(f"{m}−M0 per game: {dd.mean():.3f} [{np.percentile(bs,2.5):.3f}, {np.percentile(bs,97.5):.3f}]")
R["ptop"]=R.groupby(["m","game","team"]).pred.rank(ascending=False,method="first")==1
print("PREDICTED lead back: bias", R[R.ptop].groupby("m").e.mean().round(2).to_dict(), "MAE", R[R.ptop].groupby("m").ae.mean().round(2).to_dict(), "mean act", R[R.ptop].groupby("m").act.mean().round(1).to_dict())
# share of predicted-lead games where his share was diluted by a 1-game fill-in back
