"""
Fixed-weight blends of our P(over) with the devig market P (user ask 2026-12-28): w_ours ∈ {0,.1,…,1}, probability space
(P = w·ours + (1−w)·mkt) — no fitting.  Weight chosen on 2026 W2–10, confirmed on W11–15.
Segments: stat × line tier (main-line tercile of the player-stat: low / mid / high) × depth (main vs alt), and the validated
edge (main-line receptions UNDER) included vs excluded.  Metrics: Brier, max calibration gap (buckets n≥50), and ROI of
following the blend (bet the side with EV > +3% at the stored price; one bet per row).
"""
import os, sqlite3
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
con = sqlite3.connect(f"file:{os.path.join(ROOT, 'data', 'historical.db')}?mode=ro", uri=True)
q = pd.read_sql("""SELECT game_id, week, player_name, stat_type, line_depth, prop_line, prop_over_price, prop_under_price,
                          p_over, p_over_v12_gamma, devigged_implied, actual_value, created_at, kickoff_utc
                   FROM fantasy_forward_preds WHERE season=2026 AND actual_value IS NOT NULL AND prop_line IS NOT NULL""", con)
con.close()
q = q[pd.to_datetime(q.created_at, utc=True, format="mixed") < pd.to_datetime(q.kickoff_utc, utc=True, format="mixed")]
q = q.sort_values("created_at").groupby(["game_id", "player_name", "stat_type", "line_depth", "prop_line"]).tail(1)
q["ours"] = q.p_over_v12_gamma.fillna(q.p_over)
q = q[q.ours.notna() & q.devigged_implied.between(0.01, 0.99) & (q.actual_value != q.prop_line)].copy()
q = q[q.stat_type.isin(["receptions", "rec_yds", "rush_yds", "pass_yds"])]
q["over"] = (q.actual_value > q.prop_line).astype(float)
q["depth"] = np.where(q.line_depth.isin(["main", "stale_main"]), "main", "alt")
main = q[q.depth == "main"].groupby(["game_id", "player_name", "stat_type"]).prop_line.median().rename("main_line")
q = q.join(main, on=["game_id", "player_name", "stat_type"])
q = q[q.main_line.notna()]
q["tier"] = q.groupby("stat_type").main_line.transform(lambda x: pd.qcut(x.rank(method="first"), 3, labels=["low", "mid", "high"]))
q["edge_rule"] = (q.stat_type == "receptions") & (q.depth == "main")
W = np.round(np.arange(0, 1.01, 0.1), 1)


def metrics(d, w):
    P = w * d.ours + (1 - w) * d.devigged_implied
    brier = float(((P - d.over) ** 2).mean())
    b = pd.cut(P, [0, .1, .2, .35, .5, .65, .8, .9, 1])
    g = d.assign(P=P, b=b).groupby("b", observed=True).agg(n=("over", "size"), p=("P", "mean"), a=("over", "mean"))
    gap = float((g[g.n >= 50].a - g[g.n >= 50].p).abs().max() * 100) if (g.n >= 50).any() else np.nan
    evo = P * d.prop_over_price - 1; evu = (1 - P) * d.prop_under_price - 1
    side = np.where((evo > .03) & (evo >= evu), "o", np.where(evu > .03, "u", ""))
    r = np.where(side == "o", np.where(d.over == 1, d.prop_over_price - 1, -1), np.where(side == "u", np.where(d.over == 0, d.prop_under_price - 1, -1), np.nan))
    nb = int(np.sum(side != "")); roi = float(np.nanmean(r)) if nb else np.nan
    return brier, gap, nb, roi


rows = []
for split, d0 in (("train W2-10", q[q.week <= 10]), ("test W11-15", q[q.week >= 11])):
    for seg_name, seg in [("ALL", d0), ("ALL excl. edge rule", d0[~d0.edge_rule])] + \
            [(f"{st} {tr} {dp}", g) for (st, tr, dp), g in d0.groupby(["stat_type", "tier", "depth"], observed=True)]:
        if len(seg) < 150:
            continue
        for w in W:
            br, gap, nb, roi = metrics(seg, w)
            rows.append({"split": split, "segment": seg_name, "w_ours": w, "n": len(seg), "brier": br, "max_gap_pp": gap, "n_bets": nb, "roi": roi})
R = pd.DataFrame(rows)
R.to_csv(os.path.join(ROOT, "data", "nfl_calibration", "blend_weight_grid.csv"), index=False)
pd.set_option("display.width", 230)
tr = R[R.split == "train W2-10"]; te = R[R.split == "test W11-15"]
best = tr.loc[tr.groupby("segment").brier.idxmin(), ["segment", "w_ours", "brier"]].set_index("segment")
out = []
for seg, b in best.iterrows():
    t = te[te.segment == seg].set_index("w_ours")
    if t.empty:
        continue
    out.append({"segment": seg, "n_test": int(t.n.iloc[0]), "w_best_train": b.w_ours,
                "brier_test@best": round(t.loc[b.w_ours, "brier"], 4), "brier_test@mkt(w=0)": round(t.loc[0.0, "brier"], 4),
                "gap_pp@best": round(t.loc[b.w_ours, "max_gap_pp"], 1), "gap_pp@mkt": round(t.loc[0.0, "max_gap_pp"], 1),
                "roi@best": round(t.loc[b.w_ours, "roi"], 3) if b.w_ours > 0 else None, "bets@best": int(t.loc[b.w_ours, "n_bets"])})
print(pd.DataFrame(out).to_string(index=False))
print("\nTEST Brier by weight (ALL / ALL excl. edge rule / low-tier main by stat):")
piv = te[te.segment.isin(["ALL", "ALL excl. edge rule"] + [s for s in te.segment.unique() if " low main" in s])].pivot_table(index="segment", columns="w_ours", values="brier")
print(piv.round(4).to_string())


def market_recalibration():
    """Exploit MARKET miscalibration in soft segments (user hypothesis: low-line markets are softer).
    Per stat × tier × depth: logistic recalibration of logit(mkt P) fit on W2–10 (sklearn, C=1), applied to W11–15.
    Bet side with recalibrated EV > +3% at stored price.  Report Brier vs raw market, ROI with game-clustered CI."""
    from sklearn.linear_model import LogisticRegression
    out = []
    lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))
    for (st, tr, dp), g in q.groupby(["stat_type", "tier", "depth"], observed=True):
        a, b = g[g.week <= 10], g[g.week >= 11]
        if len(a) < 300 or len(b) < 150:
            continue
        m = LogisticRegression(C=1.0).fit(lg(a.devigged_implied.values).reshape(-1, 1), a.over.values)
        P = m.predict_proba(lg(b.devigged_implied.values).reshape(-1, 1))[:, 1]
        evo = P * b.prop_over_price.values - 1; evu = (1 - P) * b.prop_under_price.values - 1
        side = np.where((evo > .03) & (evo >= evu), 1, np.where(evu > .03, -1, 0))
        r = np.where(side == 1, np.where(b.over == 1, b.prop_over_price - 1, -1), np.where(side == -1, np.where(b.over == 0, b.prop_under_price - 1, -1), np.nan))
        bb = b.assign(r=r)[side != 0]
        if len(bb):
            gr = bb.groupby("game_id").r.agg(["sum", "size"]); rng = np.random.default_rng(0)
            idx = rng.integers(0, len(gr), (2000, len(gr)))
            bs = gr["sum"].values[idx].sum(1) / gr["size"].values[idx].sum(1)
            ci = np.percentile(bs, [2.5, 97.5])
        out.append({"segment": f"{st} {tr} {dp}", "n_test": len(b), "slope": round(float(m.coef_[0][0]), 2),
                    "brier_recal": round(float(((P - b.over) ** 2).mean()), 4), "brier_mkt": round(float(((b.devigged_implied - b.over) ** 2).mean()), 4),
                    "bets": int(len(bb)), "over_share": round(float((side[side != 0] == 1).mean()), 2) if len(bb) else None,
                    "roi": round(float(bb.r.mean()), 3) if len(bb) else None,
                    "ci": [round(float(x), 3) for x in ci] if len(bb) else None})
    print(pd.DataFrame(out).to_string(index=False))


if __name__ == "__main__" and os.environ.get("RECAL"):
    market_recalibration()
