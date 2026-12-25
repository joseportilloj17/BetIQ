"""
Pre-registered 2025 re-test of 2026-only NFL rush-prop candidates (OPEN_ITEMS NFL-RATT-U, NFL-RUSH-U, NFL-PROPS-2025).
Design fixed 2026-12-24 BEFORE looking at 2025 props:
  H1  all main-line rush-ATTEMPT unders at best price, ROI > 0           (2026: +9.1%, N=266)
  H2  rush-YDS unders where our model P(over) <= market P − 10pp, ROI > rest of unders (2026: +12.3% vs +0.2%)
  H3  all main-line rush-yds unders (context; 2026: +3.6%)
Market = data/odds_history/nfl_props/2025/*.json (kickoff−90 min snapshot); main line per book = point closest to
50/50 after devig, median point across books, best price across books at that point.
Actuals = nflverse pbp official rushing (incl. scrambles/kneels, excl. 2-pt).  Our P(over) = analysis/nfl_rush_backtest.py
simulated pre-game with fit ≤2024 (NFL_BT_SEASON=2025 NFL_BT_SIM_ONLY=1 → data/nfl_rush/bt_sims_2025.pkl).
Inference: game-clustered bootstrap (2,000) for ROI and ROI differences.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))
from nfl_rush_model import _norm  # noqa: E402

SEASON = 2025
FULL = {"Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL", "Buffalo Bills": "BUF",
        "Carolina Panthers": "CAR", "Chicago Bears": "CHI", "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE",
        "Dallas Cowboys": "DAL", "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB",
        "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX", "Kansas City Chiefs": "KC",
        "Las Vegas Raiders": "LV", "Los Angeles Chargers": "LAC", "Los Angeles Rams": "LA", "Miami Dolphins": "MIA",
        "Minnesota Vikings": "MIN", "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG",
        "New York Jets": "NYJ", "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT", "San Francisco 49ers": "SF",
        "Seattle Seahawks": "SEA", "Tampa Bay Buccaneers": "TB", "Tennessee Titans": "TEN", "Washington Commanders": "WAS"}


def market():
    rows = []
    for f in glob.glob(os.path.join(ROOT, "data", "odds_history", "nfl_props", str(SEASON), "*.json")):
        d = json.load(open(f))
        for bk in d["data"].get("bookmakers", []):
            for mk in bk["markets"]:
                for o in mk["outcomes"]:
                    rows.append({"home": FULL.get(d["home"]), "away": FULL.get(d["away"]), "book": bk["key"],
                                 "market": mk["key"], "nk": _norm(o.get("description", "")), "side": o["name"].lower(),
                                 "price": o["price"], "point": o.get("point")})
    q = pd.DataFrame(rows)
    pv = q.pivot_table(index=["home", "away", "market", "nk", "book", "point"], columns="side", values="price", aggfunc="first").reset_index()
    pv = pv.dropna(subset=["over", "under"])
    pv["p_mkt"] = (1 / pv.over) / (1 / pv.over + 1 / pv.under)
    pv["d50"] = (pv.p_mkt - 0.5).abs()
    pv = pv.sort_values("d50").groupby(["home", "away", "market", "nk", "book"]).head(1)
    med = pv.groupby(["home", "away", "market", "nk"]).point.median().rename("line").reset_index()
    pv = pv.merge(med, on=["home", "away", "market", "nk"])
    at = pv[pv.point == pv.line]           # best price among books posting the median line
    agg = at.groupby(["home", "away", "market", "nk", "line"]).agg(best_over=("over", "max"), best_under=("under", "max"),
                                                                    p_mkt=("p_mkt", "mean"), n_books=("book", "nunique")).reset_index()
    return agg


def actuals():
    p = pd.read_parquet(os.path.join(ROOT, "data", "nfl_pass", "pbp.parquet"))
    p = p[(p.season == SEASON) & (p.season_type == "REG") & (p.rush_attempt == 1) & (p.two_point_attempt != 1)]
    a = p.groupby(["game_id", "home_team", "away_team", "rusher_player_name", "rusher_player_id"]).agg(
        att=("rush_attempt", "size"), yds=("rushing_yards", "sum")).reset_index()
    pl = pd.read_parquet(os.path.join(ROOT, "data", "nfl_rush", "players.parquet"))[["gsis_id", "display_name"]]
    a = a.merge(pl, left_on="rusher_player_id", right_on="gsis_id", how="left")
    a["nk"] = a.display_name.fillna(a.rusher_player_name).map(_norm)
    return a.rename(columns={"home_team": "home", "away_team": "away"})


def boot_roi(df, won, price, B=2000, seed=0):
    g = df.assign(r=np.where(won, price - 1, -1.0)).groupby("game_id").r.agg(["sum", "size"])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), (B, len(g)))
    s, n = g["sum"].values[idx].sum(1), g["size"].values[idx].sum(1)
    return float(g["sum"].sum() / g["size"].sum()), np.percentile(s / n, [2.5, 97.5])


def main():
    mk, act = market(), actuals()
    print(f"2025 market rows: {len(mk)}  games {mk[['home','away']].drop_duplicates().shape[0]}  by market {mk.market.value_counts().to_dict()}")
    X = mk.merge(act, on=["home", "away", "nk"], how="left")
    miss = X.att.isna().mean()
    X = X[X.att.notna()].copy()       # players with a line but 0 rushes (inactive/no carries) dropped: books void DNPs
    print(f"matched to actuals {len(X)} ({miss:.1%} unmatched/DNP dropped)")
    out = {}
    for mkey, col in (("player_rush_attempts", "att"), ("player_rush_yds", "yds")):
        Y = X[(X.market == mkey) & (X[col] != X.line)].copy()
        Y["under_won"] = Y[col] < Y.line
        roi, ci = boot_roi(Y, Y.under_won.values, Y.best_under.values)
        print(f"{mkey}: N={len(Y)} games={Y.game_id.nunique()} under hit {Y.under_won.mean():.3f} ROI {roi:+.3f} 95% CI [{ci[0]:+.3f}, {ci[1]:+.3f}]")
        out[mkey] = Y
    sims = os.path.join(ROOT, "data", "nfl_rush", f"bt_sims_{SEASON}.pkl")
    if os.path.exists(sims):
        S = pd.read_pickle(sims)
        Y = out["player_rush_yds"].merge(S[["game_id", "nk", "_Y"]], on=["game_id", "nk"], how="inner")
        Y["p_ours"] = [float((a > l).mean()) for a, l in zip(Y._Y, Y.line)]
        sel = Y.p_ours <= Y.p_mkt - 0.10
        r1, c1 = boot_roi(Y[sel], Y[sel].under_won.values, Y[sel].best_under.values)
        r0, c0 = boot_roi(Y[~sel], Y[~sel].under_won.values, Y[~sel].best_under.values)
        # bootstrap the difference at game level
        rng = np.random.default_rng(1)
        gids = Y.game_id.unique()
        Y["r"] = np.where(Y.under_won, Y.best_under - 1, -1.0)
        diffs = []
        by = {g: d for g, d in Y.groupby("game_id")}
        for _ in range(2000):
            bs = pd.concat([by[g] for g in rng.choice(gids, len(gids))])
            s1 = bs[bs.p_ours <= bs.p_mkt - 0.10].r
            s0 = bs[bs.p_ours > bs.p_mkt - 0.10].r
            if len(s1) and len(s0):
                diffs.append(s1.mean() - s0.mean())
        print(f"H2 rush-yds UNDER where ours ≤ mkt−10pp: n={sel.sum()} hit {Y[sel].under_won.mean():.3f} ROI {r1:+.3f} [{c1[0]:+.3f},{c1[1]:+.3f}] "
              f"vs rest n={(~sel).sum()} ROI {r0:+.3f}; diff {r1 - r0:+.3f} 95% CI [{np.percentile(diffs, 2.5):+.3f}, {np.percentile(diffs, 97.5):+.3f}]")
        bo, bm = ((Y.p_ours - (~Y.under_won)) ** 2).mean(), ((Y.p_mkt - (~Y.under_won)) ** 2).mean()
        print(f"    Brier rush yds ours {bo:.4f} vs market {bm:.4f} (N={len(Y)})")
    else:
        print("H2 skipped: run NFL_BT_SEASON=2025 NFL_BT_MAXWEEK=18 NFL_BT_SIM_ONLY=1 analysis/nfl_rush_backtest.py first")


if __name__ == "__main__":
    main()
