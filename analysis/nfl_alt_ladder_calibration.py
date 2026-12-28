"""
Calibration + alt-ladder value of our projection distribution (user framing 2026-12-28): if our P(over) is calibrated
at every threshold and the range is tight, can we pick lines (incl. alts) by our P rather than the main line?
Data: fantasy_forward_preds (2026, graded, pre-kick rows only; one row per game×player×stat×line×depth = latest pre-kick).
P = decision layer (shifted-gamma for yardage, else stored p_over).  Outcome: actual > line (pushes dropped).
Reports per stat × depth: reliability by P bucket (pred vs actual), Brier ours vs devig market, and OVER/UNDER ROI at the
stored price by our-P bucket and by range tightness (cv = sd/mean tercile).
"""
import os, sqlite3
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
con = sqlite3.connect(f"file:{os.path.join(ROOT, 'data', 'historical.db')}?mode=ro", uri=True)
q = pd.read_sql("""SELECT game_id, player_name, stat_type, line_depth, prop_line, prop_over_price, prop_under_price,
                          p_over, p_over_v12_gamma, devigged_implied, consensus_mean, consensus_sd, actual_value,
                          created_at, kickoff_utc, model_version
                   FROM fantasy_forward_preds WHERE season=2026 AND actual_value IS NOT NULL AND prop_line IS NOT NULL""", con)
con.close()
q = q[pd.to_datetime(q.created_at, utc=True, format="mixed") < pd.to_datetime(q.kickoff_utc, utc=True, format="mixed")]
q = q.sort_values("created_at").groupby(["game_id", "player_name", "stat_type", "line_depth", "prop_line"]).tail(1)
q["P"] = q.p_over_v12_gamma.fillna(q.p_over)
q = q[q.P.notna() & (q.actual_value != q.prop_line)].copy()
q["over"] = (q.actual_value > q.prop_line).astype(float)
q["cv"] = q.consensus_sd / q.consensus_mean.replace(0, np.nan)
q["depth"] = q.line_depth.replace({"stale_main": "main"})
pd.set_option("display.width", 220)
print(f"N graded pre-kick rows: {len(q)}")
print("\nRELIABILITY (pred P(over) vs actual over rate) by stat × depth × P bucket")
q["pb"] = pd.cut(q.P, [0, .1, .2, .35, .5, .65, .8, .9, 1.0])
rel = q.groupby(["stat_type", "depth", "pb"], observed=True).agg(n=("over", "size"), pred=("P", "mean"), act=("over", "mean")).reset_index()
rel = rel[rel.n >= 40]
rel["gap_pp"] = ((rel.act - rel.pred) * 100).round(1)
print(rel.round(3).to_string(index=False))
print("\nBRIER ours vs devig market (rows with market P)")
m = q[q.devigged_implied.notna()]
print(m.groupby(["stat_type", "depth"]).apply(lambda d: pd.Series({"n": len(d), "ours": ((d.P - d.over) ** 2).mean(),
      "mkt": ((d.devigged_implied - d.over) ** 2).mean()})).round(4).to_string())
print("\nROI at stored price — OVER when our P ≥ 0.80 / UNDER when our P ≤ 0.20, by range tightness tercile (cv)")
q["tight"] = q.groupby("stat_type").cv.transform(lambda x: pd.qcut(x.rank(method="first"), 3, labels=["tight", "mid", "wide"]))
o = q[(q.P >= .8) & q.prop_over_price.notna()].copy(); o["r"] = np.where(o.over == 1, o.prop_over_price - 1, -1)
u = q[(q.P <= .2) & q.prop_under_price.notna()].copy(); u["r"] = np.where(o.over.reindex(u.index).isna() & (u.over == 0), u.prop_under_price - 1, -1) if False else np.where(u.over == 0, u.prop_under_price - 1, -1)
for name, d in (("OVER P≥.80", o), ("UNDER P≤.20", u)):
    g = d.groupby(["stat_type", "tight"], observed=True).agg(n=("r", "size"), hit=("over", lambda x: (x.mean() if name.startswith("OVER") else 1 - x.mean())),
                                                            P=("P", "mean"), be=("prop_over_price" if name.startswith("OVER") else "prop_under_price", lambda p: (1 / p).mean()),
                                                            roi=("r", "mean")).reset_index()
    print(f"\n{name}"); print(g[g.n >= 30].round(3).to_string(index=False))
