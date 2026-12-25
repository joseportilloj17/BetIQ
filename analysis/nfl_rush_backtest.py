"""
Holdout backtest for backend/nfl_rush_model.py.
Fit ≤ 2025, evaluate 2026 weeks 2..15 walk-forward (pre-game features only).
Compares: carries vs Sleeper projected rush_att; carries/yards P(over) vs devigged market lines
(player_props, last pre-kickoff snapshot, median main line across books).
Actives = backs who recorded ≥1 carry (same availability information a pre-game injury report gives;
slight leak for surprise inactives / in-game injuries — flagged).
Run: conda run -n betiq python analysis/nfl_rush_backtest.py
"""
import json
import os
import sqlite3
import sys
import urllib.request

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))
import nfl_rush_model as m  # noqa: E402

OUT = os.path.join(ROOT, "data", "nfl_rush")
SEASON = int(os.environ.get("NFL_BT_SEASON", 2026))
MAX_WEEK = int(os.environ.get("NFL_BT_MAXWEEK", 15))


def sleeper_proj(weeks):
    cache = os.path.join(OUT, f"sleeper_rb_proj_{SEASON}.parquet")
    have = pd.read_parquet(cache) if os.path.exists(cache) else pd.DataFrame(columns=["week"])
    rows = [have]
    for w in weeks:
        if w in set(have.week):
            continue
        url = f"https://api.sleeper.app/projections/nfl/{SEASON}/{w}?season_type=regular&position%5B%5D=RB"
        d = json.loads(urllib.request.urlopen(url, timeout=60).read())
        rows.append(pd.DataFrame([{"week": w, "team": x.get("team"),
                                   "name": f"{x.get('player', {}).get('first_name', '')} {x.get('player', {}).get('last_name', '')}",
                                   "s_att": x["stats"].get("rush_att"), "s_yds": x["stats"].get("rush_yd")} for x in d]))
    df = pd.concat(rows, ignore_index=True)
    df.to_parquet(cache)
    df["nk"] = df.name.map(m._norm)
    return df


def market_lines():
    con = sqlite3.connect(f"file:{os.path.join(ROOT, 'data', 'historical.db')}?mode=ro", uri=True)
    q = pd.read_sql("""SELECT fetched_at, game_date, home_team, away_team, bookmaker, market_key, player_name,
                              description, price, point, over_under, event_id
                       FROM player_props WHERE sport_key='americanfootball_nfl'
                         AND market_key IN ('player_rush_attempts','player_rush_yds')""", con)
    g = pd.read_parquet(os.path.join(OUT, "games.parquet"))
    g = g[g.season == SEASON]
    g["kick"] = pd.to_datetime(g.gameday + " " + g.gametime).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    q["fetched"] = pd.to_datetime(q.fetched_at, utc=True, format="mixed")
    q["side"] = q.over_under.fillna(q.description).str.lower()
    q["nk"] = q.player_name.fillna(q.description).map(m._norm)
    # map event → game via team full names
    full = {"Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL", "Buffalo Bills": "BUF",
            "Carolina Panthers": "CAR", "Chicago Bears": "CHI", "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE",
            "Dallas Cowboys": "DAL", "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB",
            "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX", "Kansas City Chiefs": "KC",
            "Las Vegas Raiders": "LV", "Los Angeles Chargers": "LAC", "Los Angeles Rams": "LA", "Miami Dolphins": "MIA",
            "Minnesota Vikings": "MIN", "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG",
            "New York Jets": "NYJ", "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT", "San Francisco 49ers": "SF",
            "Seattle Seahawks": "SEA", "Tampa Bay Buccaneers": "TB", "Tennessee Titans": "TEN", "Washington Commanders": "WAS"}
    q["home"] = q.home_team.map(full)
    q["away"] = q.away_team.map(full)
    q = q.merge(g[["game_id", "week", "home_team", "away_team", "kick"]].rename(columns={"home_team": "home", "away_team": "away"}),
                on=["home", "away"], how="inner")
    q = q[q.fetched < q.kick]
    last = q.groupby(["game_id", "bookmaker", "market_key"]).fetched.transform("max")
    q = q[q.fetched == last]
    piv = q.pivot_table(index=["game_id", "week", "nk", "market_key", "bookmaker", "point"], columns="side", values="price", aggfunc="first").reset_index()
    piv = piv.dropna(subset=["over", "under"])
    piv["p_mkt"] = (1 / piv.over) / (1 / piv.over + 1 / piv.under)
    # main line = book's point closest to 50/50, then median point across books
    piv["d50"] = (piv.p_mkt - 0.5).abs()
    piv = piv.sort_values("d50").groupby(["game_id", "nk", "market_key", "bookmaker"]).head(1)
    agg = piv.groupby(["game_id", "week", "nk", "market_key"]).agg(
        line=("point", "median"), p_mkt=("p_mkt", "mean"), best_over=("over", "max"), best_under=("under", "max"),
        n_books=("bookmaker", "nunique")).reset_index()
    # keep only rows at the median line
    return agg


def main():
    mdl = m.build(fit_through=SEASON - 1)
    c = m._CACHE
    tg, pgm, to, Gd, r = c["tg"], c["pgm"], c["to"], c["Gd"], c["r"]
    dep = pd.read_parquet(os.path.join(OUT, f"depth_{SEASON}.parquet"))
    dep = dep[dep.pos_abb == "RB"].copy()
    dep["dt"] = pd.to_datetime(dep.dt, utc=True)
    g = pd.read_parquet(os.path.join(OUT, "games.parquet"))
    g = g[g.season == SEASON]
    kick = dict(zip(g.game_id, pd.to_datetime(g.gameday).dt.tz_localize("UTC")))
    pri = mdl["rank_prior"]["depth"]
    rows = []
    T = tg[(tg.season == SEASON) & (tg.week >= 2) & (tg.week <= MAX_WEEK)]
    P = c["P"]
    lgy = mdl["lgy"]
    pyp = pgm.set_index(["game_id", "nk"]).p_ypc.to_dict()
    last_top = {}
    for (team, gid), grp in P.sort_values(["season", "week"]).groupby(["team", "game_id"], sort=False):
        pass
    tops = P.sort_values(["season", "week"]).loc[P.groupby(["game_id", "team"]).car.idxmax()][["game_id", "team", "key", "season", "week"]]
    tops = tops.sort_values(["season", "week"])
    tops["prev_top"] = tops.groupby("team").key.shift(1)
    prev_top = dict(zip(zip(tops.game_id, tops.team), tops.prev_top))
    st_ypc = {}
    for i, t in enumerate(T.itertuples()):
        pg = P[(P.game_id == t.game_id) & (P.team == t.posteam)]
        if pg.empty:
            continue
        pg = pg.sort_values("h_share", ascending=False)
        backs = []
        for j, b in enumerate(pg.itertuples()):
            rp = pri.get(j + 1, pri.get(str(j + 1), 0.04)) if j < 3 else 0.03
            s = b.h_share if b.h_n > 0 else rp
            # pre-game player ypc: last EWMA value before this game
            hist = pgm[(pgm.nk == b.nk) & ((pgm.season * 100 + pgm.week) < t.season * 100 + t.week)]
            p_ypc = float(hist.p_ypc.iloc[-1]) if len(hist) else lgy
            pid = hist.rusher_player_id.iloc[-1] if len(hist) else b.key
            backs.append({"id": pid, "name": b.player, "share": s, "p_ypc": p_ypc, "rank": j + 1,
                          "act": b.car, "nk": b.nk})
        tot = sum(x["share"] for x in backs)
        for x in backs:
            x["share"] /= tot
        rc = prev_top.get((t.game_id, t.posteam)) not in set(pg.key)
        b0 = pgm[(pgm.game_id == t.game_id) & (pgm.posteam == t.posteam)]
        b0 = b0.iloc[0] if len(b0) else None
        feats = {"team_rate": t.team_rate, "opp_allow": t.opp_allow, "exp_margin": t.exp_margin, "total": t.total,
                 "wind_hi": t.wind_hi,
                 "off_ybc": b0.off_ybc if b0 is not None else mdl["lgb"], "def_ybc": b0.def_ybc if b0 is not None else mdl["lgb"],
                 "def_yac": b0.def_yac if b0 is not None else mdl["lga"], "dir_def": b0.dir_def if b0 is not None else 0.0}
        pools = m._pools(r, max_key=t.season * 100 + t.week)
        sim = m.simulate_team(feats, backs, pools, k=3000, seed=i, max_season=SEASON - 1, conc=10.0 if rc else 25.0)
        act = pgm[(pgm.game_id == t.game_id) & (pgm.posteam == t.posteam)].set_index("nk")
        for pl, b in zip(sim["players"], backs):
            a = act.loc[b["nk"]] if b["nk"] in act.index else None
            rows.append({"game_id": t.game_id, "week": t.week, "team": t.posteam, "id": b["id"], "name": b["name"],
                         "nk": b["nk"], "act_car": b["act"], "act_yds": float(a.yds) if a is not None else 0.0,
                         "act_long": float(a.long) if a is not None else 0.0, "role_change": rc,
                         "car_mean": pl["carries"]["mean"], "yds_mean": pl["rush_yds"]["mean"], "yds_med": pl["rush_yds"]["median"],
                         "team_pred": sim["team_rb_carries"]["mean"], "team_act": t.rb_car,
                         "_C": pl["_C"], "_Y": pl["_Y"], "_L": pl["_L"]})
    B = pd.DataFrame(rows)
    print(f"player-games {len(B)}  team-games {B.groupby(['game_id','team']).ngroups}")
    if os.environ.get("NFL_BT_SIM_ONLY"):
        B.to_pickle(os.path.join(OUT, f"bt_sims_{SEASON}.pkl"))   # arrays kept for external market re-tests
        return B
    tm = B.drop_duplicates(["game_id", "team"])
    print(f"TEAM RB carries MAE {np.abs(tm.team_pred - tm.team_act).mean():.2f}  (season-avg baseline "
          f"{np.abs(T.team_rate - T.rb_car).mean():.2f}); mean pred {tm.team_pred.mean():.1f} act {tm.team_act.mean():.1f}")
    print(f"PLAYER carries MAE {np.abs(B.car_mean - B.act_car).mean():.2f}; yds MAE(mean) {np.abs(B.yds_mean - B.act_yds).mean():.1f}"
          f"  | role-change games N={B.role_change.sum()} carries MAE {np.abs(B.car_mean - B.act_car)[B.role_change].mean():.2f}")
    Bc = B   # unconditional; conditioning on a carry biased the check (fixed 2026-12-24)
    # calibration of longest rush
    for x in (10, 20, 30):
        pr = np.array([(l >= x).mean() for l in Bc._L])
        ac = (Bc.act_long >= x).astype(float)
        print(f"P(longest ≥ {x}): mean pred {pr.mean():.3f}  actual {ac.mean():.3f}  Brier {((pr - ac) ** 2).mean():.4f} "
              f"vs base {((ac.mean() - ac) ** 2).mean():.4f}")
    # Sleeper comparison
    sp = sleeper_proj(sorted(B.week.unique()))
    J = B.merge(sp[["week", "team", "nk", "s_att", "s_yds"]], on=["week", "team", "nk"], how="inner").dropna(subset=["s_att"])
    print(f"vs Sleeper (matched N={len(J)}): carries MAE ours {np.abs(J.car_mean - J.act_car).mean():.2f}  "
          f"Sleeper {np.abs(J.s_att - J.act_car).mean():.2f}  blend50 {np.abs((J.car_mean + J.s_att) / 2 - J.act_car).mean():.2f}; "
          f"yds MAE ours {np.abs(J.yds_mean - J.act_yds).mean():.1f} Sleeper {np.abs(J.s_yds - J.act_yds).mean():.1f}")
    # markets
    mk = market_lines()
    res = {}
    for mkey, arr, act in (("player_rush_attempts", "_C", "act_car"), ("player_rush_yds", "_Y", "act_yds")):
        X = B.merge(mk[mk.market_key == mkey], on=["game_id", "week", "nk"], how="inner")
        X = X[X.n_books >= 1]
        X["p_ours"] = [float((a > l).mean()) for a, l in zip(X[arr], X.line)]
        X["y"] = (X[act] > X.line).astype(float)
        X = X[X[act] != X.line]
        bo, bm = ((X.p_ours - X.y) ** 2).mean(), ((X.p_mkt - X.y) ** 2).mean()
        print(f"\n{mkey}: N={len(X)} games={X.game_id.nunique()}  Brier ours {bo:.4f}  market {bm:.4f}  "
              f"mean p_ours {X.p_ours.mean():.3f} p_mkt {X.p_mkt.mean():.3f} actual over {X.y.mean():.3f}")
        for thr in (0.05, 0.10):
            ov = X[X.p_ours - X.p_mkt >= thr]
            un = X[X.p_mkt - X.p_ours >= thr]
            roi_o = (ov.y * ov.best_over - 1).mean() if len(ov) else np.nan
            roi_u = ((1 - un.y) * un.best_under - 1).mean() if len(un) else np.nan
            print(f"  gap≥{thr:.0%}: OVER n={len(ov)} hit {ov.y.mean():.3f} ROI {roi_o:+.3f} | UNDER n={len(un)} hit {1 - un.y.mean():.3f} ROI {roi_u:+.3f}")
        # game-clustered se for blended prob improvement
        X["d"] = (X.p_mkt - X.y) ** 2 - (X.p_ours - X.y) ** 2
        gm = X.groupby("game_id").d.mean()
        print(f"  Brier gain (mkt-ours) {X.d.mean():+.4f}  game-clustered se {gm.std() / np.sqrt(len(gm)):.4f}")
        res[mkey] = X.drop(columns=["_C", "_Y", "_L"])
    B.drop(columns=["_C", "_Y", "_L"]).to_parquet(os.path.join(OUT, f"backtest_{SEASON}.parquet"))
    for k_, v in res.items():
        v.to_parquet(os.path.join(OUT, f"backtest_{SEASON}_{k_}.parquet"))


if __name__ == "__main__":
    main()
