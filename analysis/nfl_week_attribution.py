"""
Why-right / why-wrong attribution for a week's main-line props (needs analysis/nfl_week_props_review.py and
analysis/nfl_week_review.py outputs for the week).
Per graded prop: game script (actual total − market total, actual margin − spread, from the player's side),
volume (targets / carries vs player's last-6-games average from Sleeper), efficiency (catch rate, yds/target, ypc).
Then: under hit rate by game-script bucket; for unders that LOST and overs that LOST, which driver explains it.
Usage: python analysis/nfl_week_attribution.py 16
"""
import os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))
import fantasy_projections as fp
from nfl_rush_model import _norm
SEASON, WEEK = 2026, int(sys.argv[1]) if len(sys.argv) > 1 else 16
FULL = {v: k for k, v in __import__("nfl_quarters")._FULL.items()}; FULL["LA"] = FULL["LAR"]
ABB = {v: k for k, v in FULL.items()}


def raw(week):
    db = fp._sleeper_player_db()
    out = {}
    for e in fp._get(f"https://api.sleeper.com/stats/nfl/{SEASON}/{week}?season_type=regular", timeout=20) or []:
        pi = db.get(str(e.get("player_id")), {})
        s = e.get("stats") or {}
        if pi.get("position") in ("QB", "RB", "WR", "TE") and ((s.get("gp") or 0) > 0 or (s.get("off_snp") or 0) > 0):
            out[_norm(pi.get("full_name", ""))] = {"team": pi.get("team"), "tgt": s.get("rec_tgt", 0) or 0, "rec": s.get("rec", 0) or 0,
                                                   "rec_yd": s.get("rec_yd", 0) or 0, "car": s.get("rush_att", 0) or 0,
                                                   "rush_yd": s.get("rush_yd", 0) or 0, "pass_att": s.get("pass_att", 0) or 0}
    return out


def main():
    L = pd.read_csv(os.path.join(ROOT, "data", f"nfl_week_props_review_{SEASON}_w{WEEK}.csv"))
    G = pd.read_csv(os.path.join(ROOT, "data", f"nfl_week_review_{SEASON}_w{WEEK}.csv"))
    G["home"] = G.game.str.split("@").str[1]; G["away"] = G.game.str.split("@").str[0]
    cur = raw(WEEK)
    hist = [raw(w) for w in range(max(1, WEEK - 6), WEEK)]
    rows = []
    for _, r in L.iterrows():
        a = cur.get(r.nk)
        if not a:
            continue
        h = [x[r.nk] for x in hist if r.nk in x]
        if len(h) < 2:
            continue
        team = a["team"]
        hk, ak = ABB.get(r.home_team), ABB.get(r.away_team)
        g = G[(G.home == hk) & (G.away == ak)]
        if g.empty:
            continue
        g = g.iloc[0]
        side = 1 if team in (hk, "LAR" if hk == "LA" else hk) else -1
        avg = lambda k: float(np.mean([x[k] for x in h]))
        rows.append({"market": r.market_key, "nk": r.nk, "line": r.line, "actual": r.actual, "under_won": r.under_won,
                     "tot_dev": g.actual_total - g.total_mkt, "mar_dev": side * (g.actual_margin - g.margin_mkt),
                     "tgt": a["tgt"], "tgt_avg": avg("tgt"), "car": a["car"], "car_avg": avg("car"),
                     "cr": a["rec"] / a["tgt"] if a["tgt"] else np.nan,
                     "cr_avg": avg("rec") / avg("tgt") if avg("tgt") else np.nan,
                     "ypt": a["rec_yd"] / a["tgt"] if a["tgt"] else np.nan,
                     "ypt_avg": avg("rec_yd") / avg("tgt") if avg("tgt") else np.nan,
                     "ypc": a["rush_yd"] / a["car"] if a["car"] else np.nan,
                     "ypc_avg": avg("rush_yd") / avg("car") if avg("car") else np.nan})
    D = pd.DataFrame(rows)
    D["script"] = pd.cut(D.tot_dev, [-99, -7, 7, 99], labels=["total ≥7 under mkt", "within 7", "total ≥7 over mkt"])
    print(f"{SEASON} W{WEEK}: {len(D)} props with ≥2 prior games\n\nUNDER hit rate by game script (actual total vs market total):")
    print(D.groupby(["market", "script"], observed=True).under_won.agg(["size", "mean"]).round(2).to_string())
    rec = D[D.market.isin(["player_receptions", "player_reception_yds"])].copy()
    rec["vol"] = rec.tgt - rec.tgt_avg
    print("\nReceiving props — volume vs efficiency (actual − player's last-6 avg):")
    print(rec.groupby(["market", "under_won"]).agg(n=("vol", "size"), d_targets=("vol", "mean"),
          d_catch_rate=("cr", lambda x: (x - rec.loc[x.index, "cr_avg"]).mean()),
          d_yds_per_tgt=("ypt", lambda x: (x - rec.loc[x.index, "ypt_avg"]).mean())).round(2).to_string())
    ru = D[D.market == "player_rush_yds"].copy()
    print("\nRush yds — carries vs ypc (actual − last-6 avg):")
    print(ru.groupby("under_won").agg(n=("car", "size"), d_carries=("car", lambda x: (x - ru.loc[x.index, "car_avg"]).mean()),
          d_ypc=("ypc", lambda x: (x - ru.loc[x.index, "ypc_avg"]).mean())).round(2).to_string())
    # receptions-under losses: what drove them
    lost = rec[(rec.market == "player_receptions") & (~rec.under_won)]
    print(f"\nReceptions UNDER losses (N={len(lost)}): targets ≥ avg+2 in {np.mean(lost.vol >= 2):.0%}; "
          f"catch rate ≥ avg+15pp in {np.mean((lost.cr - lost.cr_avg) >= .15):.0%}; game total ≥7 over mkt in {np.mean(lost.tot_dev >= 7):.0%}")
    D.to_csv(os.path.join(ROOT, "data", f"nfl_week_attribution_{SEASON}_w{WEEK}.csv"), index=False)


if __name__ == "__main__":
    main()
