"""
PRE-REGISTERED (written 2026-12-28 BEFORE running): is the validated main-line receptions-UNDER edge stronger when
the receiver faces an UNFAVOURABLE forecast coverage?

Bet universe: main-line receptions UNDER at best book (NFL_PROP_PLAYBOOK §1), main line built as
analysis/nfl_week_props_review.py: per-book most balanced point (no-vig P closest to 50%), median point across books,
best UNDER price among books posting that median point; require ≥2 books at the median point. Last pre-kick snapshot.
  2025 lines: data/odds_history/nfl_props/2025_wXX_*.json (single snapshot ~2h pre-kick).
  2026 W2–15 lines: historical.db player_props (mode=ro), market player_receptions, last fetch per book before kickoff
  (kickoff = nflverse schedule gameday+gametime ET via backend/nfl_sched patch).
Actuals: receptions = nflverse pbp complete_pass by receiver (data/nfl_pass/pbp.parquet; 2026 through W15). Player must
have ≥1 offensive snap in that game (data/nfl_rush/snaps.parquet) else DNP → dropped. Shut-outs (snaps, 0 catches) = 0.
Pushes (integer lines hit exactly) dropped.

Coverage shift per player-game (season-relative because NGS man labels drift: league man .41/.49/.31 in 2023/24/25):
  player split from the PRIOR season (analysis/nfl_coverage_matchup_heterogeneity.splits, k=50 shrink):
      r_man, r_zone, r_all = targets per on-field labelled dropback vs man / vs zone / overall.
  forecast = PRIMARY M2 (live-2026-feasible ridge from analysis/nfl_coverage_forecast.py): predicted deviation of the
      opponent's game man rate from the league running mean (season-relative).
      2025 bets: M2 trained on 2023–24.  2026 bets: M2 trained on 2023–25 (its deployable form; 2026 never in training).
      Secondary, descriptive only (2025): M1 and B0 (deviation of the defense in-season EWMA from the league mean).
  shift = forecast_man_deviation × (r_man − r_zone) / r_all  — proportional change in the player's target rate
      attributable to the opponent's forecast coverage tilt.  Negative = unfavourable.
  Players without a prior-season split with ≥150 labelled on-field dropbacks are excluded (no split to apply).

Hypothesis H: ROI(UNDER | shift ≤ 25th pct of shift within season) − ROI(UNDER | rest) > 0.
GATE: PASS iff 2025 difference > 0 with game-clustered bootstrap 95% CI excluding 0 AND 2026 point estimate > 0
(2026 CI reported).  Also reported: ROI / hit rate / mean no-vig P(under) per bucket, N, shift-quartile monotonicity.
Output: data/nfl_personnel/rec_under_coverage.json
"""
import glob
import json
import os
import sqlite3
import sys
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))
import nfl_coverage_forecast as CF  # noqa: E402
import nfl_coverage_matchup_heterogeneity as H  # noqa: E402
import nfl_sched  # noqa: E402,F401
from nfl_quarters import _FULL  # noqa: E402
from nfl_rush_model import _norm  # noqa: E402

OUT = os.path.join(D, "nfl_personnel", "rec_under_coverage.json")
ABBR = {k: ("LA" if v == "LAR" else v) for k, v in _FULL.items()}   # full name → nflverse abbr


def main_lines(rows):
    """rows: DataFrame [gkey, book, player, side, price, point] (one snapshot per book) → main line per (gkey, player)."""
    q = rows.copy()
    pv = q.pivot_table(index=["gkey", "player", "book", "point"], columns="side", values="price", aggfunc="first").reset_index()
    pv = pv.dropna(subset=["over", "under"])
    pv["p_over_nv"] = (1 / pv.over) / (1 / pv.over + 1 / pv.under)
    pv["d50"] = (pv.p_over_nv - 0.5).abs()
    pv = pv.sort_values("d50").groupby(["gkey", "player", "book"]).head(1)
    med = pv.groupby(["gkey", "player"]).point.median().rename("line").reset_index()
    pv = pv.merge(med, on=["gkey", "player"])
    at = pv[pv.point == pv.line]
    L = at.groupby(["gkey", "player", "line"]).agg(best_under=("under", "max"), p_over_nv=("p_over_nv", "mean"),
                                                   n_books=("book", "nunique")).reset_index()
    return L[L.n_books >= 2]


def lines_2025():
    rows = []
    for f in glob.glob(os.path.join(D, "odds_history", "nfl_props", "2025_w*.json")):
        d = json.load(open(f))
        ev = d["event"]
        data = (d.get("resp") or {}).get("data") or {}
        gkey = (2025, ABBR.get(ev["home_team"]), ABBR.get(ev["away_team"]))
        for b in data.get("bookmakers", []):
            for m in b["markets"]:
                if m["key"] != "player_receptions":
                    continue
                for o in m["outcomes"]:
                    rows.append({"gkey": gkey, "book": b["key"], "player": _norm(o.get("description", "")),
                                 "side": o["name"].lower(), "price": o["price"], "point": o.get("point")})
    return main_lines(pd.DataFrame(rows))


def lines_2026():
    import nfl_data_py as nfl
    s = nfl.import_schedules([2026])
    s = s[(s.game_type == "REG") & s.week.between(2, 15)]
    ko = {}
    inv = {v: k for k, v in ABBR.items()}
    for _, g in s.iterrows():
        k = datetime.strptime(f"{g.gameday} {g.gametime}", "%Y-%m-%d %H:%M").replace(tzinfo=ZoneInfo("America/New_York"))
        ko[(inv.get(g.home_team), inv.get(g.away_team))] = (k.astimezone(timezone.utc), (2026, g.home_team, g.away_team))
    con = sqlite3.connect(f"file:{os.path.join(D, 'historical.db')}?mode=ro", uri=True)
    q = pd.read_sql("""SELECT fetched_at, home_team, away_team, bookmaker, player_name, description, price, point, over_under
                       FROM player_props WHERE sport_key='americanfootball_nfl' AND market_key='player_receptions'
                       AND game_date BETWEEN '2026-09-01' AND '2026-12-22'""", con)
    con.close()
    q["k"] = list(zip(q.home_team, q.away_team))
    q = q[q.k.isin(ko)]
    q["ko"] = q.k.map(lambda x: ko[x][0])
    q["gkey"] = q.k.map(lambda x: ko[x][1])
    q["ft"] = pd.to_datetime(q.fetched_at, utc=True)
    q = q[q.ft < pd.to_datetime(q.ko, utc=True)]
    q = q[q.ft == q.groupby(["gkey", "bookmaker"]).ft.transform("max")]
    q = q.rename(columns={"bookmaker": "book"})
    q["side"] = q.over_under.fillna(q.description).str.lower()
    q["player"] = q.player_name.fillna(q.description).map(_norm)
    return main_lines(q[["gkey", "book", "player", "side", "price", "point"]])


def actuals(season, p):
    """(gkey, player_norm) → receptions, team, gsis, game_id for players with ≥1 offensive snap."""
    sn = pd.read_parquet(os.path.join(D, "nfl_rush", "snaps.parquet"))
    sn = sn[(sn.season == season) & (sn.game_type == "REG") & (sn.offense_snaps > 0)]
    pl = pd.read_parquet(os.path.join(D, "nfl_rush", "players.parquet"))[["gsis_id", "pfr_id"]].dropna()
    sn = sn.merge(pl, left_on="pfr_player_id", right_on="pfr_id", how="left")
    meta = p[p.season == season].drop_duplicates("game_id")[["game_id", "home_team", "away_team"]]
    sn = sn.merge(meta, on="game_id", how="inner")
    rec = p[(p.season == season) & (p.complete_pass == 1)].groupby(["game_id", "receiver_player_id"]).size().rename("rec")
    sn["rec"] = [rec.get((g, i), 0) for g, i in zip(sn.game_id, sn.gsis_id)]
    sn["gkey"] = list(zip([season] * len(sn), sn.home_team, sn.away_team))
    sn["player"] = sn.player.map(_norm)
    return sn[["gkey", "player", "game_id", "team", "gsis_id", "week", "rec"]].drop_duplicates(["gkey", "player"])


def boot_diff(df, B=2000, seed=0):
    g = df.groupby("game_id")
    gs = list(g.groups)
    parts = {k: (v.r.values, v.unf.values) for k, v in g}
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(B):
        pick = rng.choice(len(gs), len(gs))
        r = np.concatenate([parts[gs[i]][0] for i in pick])
        u = np.concatenate([parts[gs[i]][1] for i in pick])
        if u.any() and (~u).any():
            out.append(r[u].mean() - r[~u].mean())
    return np.percentile(out, [2.5, 97.5])


def bucket_stats(df):
    return {"n": int(len(df)), "roi": round(float(df.r.mean()), 4), "hit": round(float(df.won.mean()), 4),
            "nv_p_under": round(float((1 - df.p_over_nv).mean()), 4)}


def evaluate(B, label):
    B = B.copy()
    B["q"] = pd.qcut(B["shift"], 4, labels=False, duplicates="drop")
    cut = B["shift"].quantile(0.25)
    B["unf"] = B["shift"] <= cut
    diff = B[B.unf].r.mean() - B[~B.unf].r.mean()
    ci = boot_diff(B)
    quart = {int(k): bucket_stats(g) for k, g in B.groupby("q")}
    res = {"label": label, "n": int(len(B)), "games": int(B.game_id.nunique()), "cut_25pct": round(float(cut), 4),
           "unfavourable": bucket_stats(B[B.unf]), "rest": bucket_stats(B[~B.unf]), "all": bucket_stats(B),
           "diff_roi": round(float(diff), 4), "ci": [round(float(c), 4) for c in ci], "quartiles_low_to_high_shift": quart}
    print(f"{label}: N {len(B)} ({B.game_id.nunique()} games)  UNF ROI {res['unfavourable']['roi']:+.3f} hit {res['unfavourable']['hit']:.3f} "
          f"(n {res['unfavourable']['n']}) | REST ROI {res['rest']['roi']:+.3f} hit {res['rest']['hit']:.3f} | diff {diff:+.3f} "
          f"[{ci[0]:+.3f}, {ci[1]:+.3f}] | quartile ROI: " + " ".join(f"Q{k}:{v['roi']:+.3f}" for k, v in quart.items()))
    return res


def build(season, L, A, S, F, fc_col):
    X = L.merge(A, on=["gkey", "player"], how="inner")
    X = X[X.rec != X.line].copy()
    X["won"] = X.rec < X.line
    X["r"] = np.where(X.won, X.best_under - 1, -1.0)
    X = X.merge(S, left_on="gsis_id", right_index=True, how="inner")
    X = X[(X.n_man + X.n_zone) >= 150]
    fc = F[F.season == season].set_index(["game_id", "posteam"])[fc_col]
    X["fc_dev"] = [fc.get((g, t), np.nan) for g, t in zip(X.game_id, X.team)]
    X = X[X.fc_dev.notna() & (X.r_all > 0)]
    X["shift"] = X.fc_dev * (X.r_man - X.r_zone) / X.r_all
    return X


def main():
    p = pd.read_parquet(os.path.join(D, "nfl_pass", "pbp.parquet"),
                        columns=["game_id", "season", "week", "season_type", "posteam", "home_team", "away_team",
                                 "complete_pass", "receiver_player_id"])
    p = p[p.season_type == "REG"]
    pf = CF.pbp()
    F = CF.game_tables(pf)
    F, lg = CF.build_features(F)
    lab = F[F.man.notna() & (F.n >= 10)]
    m2_2324 = CF.fit(lab[lab.season.isin([2023, 2024])], CF.M2)
    m1_2324 = CF.fit(lab[lab.season.isin([2023, 2024])], CF.M1)
    m2_2325 = CF.fit(lab[lab.season.isin([2023, 2024, 2025])], CF.M2)
    # forecasts as deviations from the league running mean (season-relative)
    F["M2dev"] = np.nan
    F["M1dev"] = np.nan
    i25, i26 = F.season == 2025, F.season == 2026
    F.loc[i25, "M2dev"] = CF.predict(m2_2324, F[i25]) - F.loc[i25, "lg_run"]
    F.loc[i25, "M1dev"] = CF.predict(m1_2324, F[i25]) - F.loc[i25, "lg_run"]
    F.loc[i26, "M2dev"] = CF.predict(m2_2325, F[i26]) - F.loc[i26, "lg_run"]
    F["B0dev"] = F.B0 - F.lg_run
    S24 = H.splits(H.load(2024), 50.0)
    S25 = H.splits(H.load(2025), 50.0)
    L25, L26 = lines_2025(), lines_2026()
    A25, A26 = actuals(2025, p), actuals(2026, p)
    print(f"lines: 2025 {len(L25)} main receptions lines; 2026 {len(L26)}")
    res = {"pre_registered": __doc__.strip().split("\n")[0]}
    X25 = build(2025, L25, A25, S24, F, "M2dev")
    X26 = build(2026, L26, A26, S25, F, "M2dev")
    X26 = X26[X26.week.between(2, 15)]
    res["primary_2025_M2"] = evaluate(X25, "2025 M2 (primary)")
    res["replication_2026_M2"] = evaluate(X26, "2026 W2–15 M2 (replication)")
    res["secondary_2025_M1"] = evaluate(build(2025, L25, A25, S24, F, "M1dev"), "2025 M1 (descriptive)")
    res["secondary_2025_B0"] = evaluate(build(2025, L25, A25, S24, F, "B0dev"), "2025 B0 (descriptive)")
    p25, p26 = res["primary_2025_M2"], res["replication_2026_M2"]
    res["gate"] = {"pass": bool(p25["diff_roi"] > 0 and p25["ci"][0] > 0 and p26["diff_roi"] > 0),
                   "rule": "2025 diff>0 with CI excluding 0 AND 2026 diff>0"}
    res["base_rate_check"] = {"2025_all_unders": p25["all"], "2026_all_unders": p26["all"]}
    print("GATE:", "PASS" if res["gate"]["pass"] else "FAIL")
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
