"""
nfl_quarters.py — Quarter-by-quarter splits for NFL games (Games & Edges expand panel).

Build step (build_tables) reads nflverse play-by-play + schedules and writes durable
parquet files to data/nfl_quarters/ (no DB writes):
  quarter_scores.parquet   one row per game × quarter (home/away points, closing spread/total)
  player_quarters.parquet  one row per player × game × quarter (pass/rush/rec yds, receptions, targets)
  meta.json                build time, seasons, backtest of the quarter probability method

Quarter probability method (league-level, anchored to the full-game market):
  For quarter q, take historical games (2021+) whose closing spread is within ±1.5 of this
  game's spread (home-perspective) and whose total is within ±3.5; the empirical distribution
  of quarter margin / quarter total among those neighbours gives P(home wins q), P(tie),
  P(away wins q), fair quarter total, and P(over) at standard quarter lines.  Ties are
  common in quarters (~20–30%), so they are reported explicitly.
  Backtest: neighbours drawn only from 2021–2024, evaluated on 2025–2026 (Brier vs base rate).

Team-specific quarter tendencies are shown as history only (not used in probabilities);
per-player quarter progression is season-to-date, shrunk toward the position-level split.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timezone

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)
_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "nfl_quarters"))
_U = "https://github.com/nflverse/nflverse-data/releases/download/"
_SCHED = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
SEASONS = [2021, 2022, 2023, 2024, 2025, 2026]
STATUS: dict = {"running": False}
_LOCK = threading.Lock()
_CACHE: dict = {}

_PBP_COLS = ["game_id", "season", "week", "season_type", "qtr", "home_team", "away_team",
             "total_home_score", "total_away_score", "posteam", "two_point_attempt",
             "passer_player_id", "passer_player_name", "rusher_player_id", "rusher_player_name",
             "receiver_player_id", "receiver_player_name", "passing_yards", "rushing_yards",
             "receiving_yards", "complete_pass", "pass_attempt", "sack"]
_TEAM_FIX = {"LA": "LAR", "OAK": "LV", "SD": "LAC", "STL": "LAR", "WSH": "WAS"}
STATS = ["pass_yds", "rush_yds", "rec_yds", "receptions"]
_PRIOR_GAMES = 8   # shrinkage weight (games) toward position-level quarter split


_FULL = {
    "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL", "Baltimore Ravens": "BAL", "Buffalo Bills": "BUF",
    "Carolina Panthers": "CAR", "Chicago Bears": "CHI", "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE",
    "Dallas Cowboys": "DAL", "Denver Broncos": "DEN", "Detroit Lions": "DET", "Green Bay Packers": "GB",
    "Houston Texans": "HOU", "Indianapolis Colts": "IND", "Jacksonville Jaguars": "JAX", "Kansas City Chiefs": "KC",
    "Las Vegas Raiders": "LV", "Los Angeles Chargers": "LAC", "Los Angeles Rams": "LAR", "Miami Dolphins": "MIA",
    "Minnesota Vikings": "MIN", "New England Patriots": "NE", "New Orleans Saints": "NO", "New York Giants": "NYG",
    "New York Jets": "NYJ", "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT", "San Francisco 49ers": "SF",
    "Seattle Seahawks": "SEA", "Tampa Bay Buccaneers": "TB", "Tennessee Titans": "TEN", "Washington Commanders": "WAS",
}


def _fix(t):
    t = _FULL.get(t, t)
    return _TEAM_FIX.get(t, t)


# ─────────────────────────────── build ───────────────────────────────
def build_tables(seasons=None) -> dict:
    seasons = seasons or SEASONS
    os.makedirs(_DIR, exist_ok=True)
    frames = []
    for y in seasons:
        try:
            frames.append(pd.read_parquet(f"{_U}pbp/play_by_play_{y}.parquet", columns=_PBP_COLS))
        except Exception as exc:
            logger.warning("[NFLQuarters] pbp %s unavailable: %s", y, exc)
    if not frames:
        raise RuntimeError("no play-by-play loaded")
    pbp = pd.concat(frames, ignore_index=True)
    pbp = pbp[(pbp.season_type == "REG") & pbp.qtr.between(1, 5)]
    for c in ("home_team", "away_team", "posteam"):
        pbp[c] = pbp[c].map(_fix)

    # quarter scores: end-of-quarter cumulative score, differenced
    end = (pbp.groupby(["game_id", "season", "week", "home_team", "away_team", "qtr"])
              [["total_home_score", "total_away_score"]].max().reset_index())
    end = end.sort_values(["game_id", "qtr"])
    for side in ("home", "away"):
        cum = end.groupby("game_id")[f"total_{side}_score"].cummax()
        end[f"{side}_pts"] = cum - cum.groupby(end.game_id).shift(1).fillna(0)
    qs = end[["game_id", "season", "week", "home_team", "away_team", "qtr", "home_pts", "away_pts"]].copy()

    sch = pd.read_csv(_SCHED)
    sch = sch[(sch.game_type == "REG") & sch.season.isin(seasons)][["game_id", "spread_line", "total_line", "home_score", "away_score"]]
    qs = qs.merge(sch, on="game_id", how="left")
    # sanity: end-of-game cumulative must match final score
    fin = qs.groupby("game_id").agg(h=("home_pts", "sum"), a=("away_pts", "sum"), hs=("home_score", "first"), as_=("away_score", "first"))
    mism = ((fin.h != fin.hs) | (fin.a != fin.as_)) & fin.hs.notna()
    if mism.mean() > 0.02:
        logger.warning("[NFLQuarters] %.1f%% of games: quarter sums != final score", 100 * mism.mean())
    qs.to_parquet(os.path.join(_DIR, "quarter_scores.parquet"))

    # player quarters
    p = pbp[pbp.two_point_attempt != 1]
    parts = []
    m = p.passer_player_id.notna() & (p.sack != 1)
    parts.append(p[m].groupby(["game_id", "season", "week", "posteam", "qtr", "passer_player_id", "passer_player_name"])
                 .passing_yards.sum().reset_index()
                 .rename(columns={"passer_player_id": "player_id", "passer_player_name": "name", "passing_yards": "pass_yds"}))
    m = p.rusher_player_id.notna()
    parts.append(p[m].groupby(["game_id", "season", "week", "posteam", "qtr", "rusher_player_id", "rusher_player_name"])
                 .rushing_yards.sum().reset_index()
                 .rename(columns={"rusher_player_id": "player_id", "rusher_player_name": "name", "rushing_yards": "rush_yds"}))
    m = p.receiver_player_id.notna() & (p.pass_attempt == 1)
    parts.append(p[m].groupby(["game_id", "season", "week", "posteam", "qtr", "receiver_player_id", "receiver_player_name"])
                 .agg(rec_yds=("receiving_yards", "sum"), receptions=("complete_pass", "sum"), targets=("pass_attempt", "sum"))
                 .reset_index().rename(columns={"receiver_player_id": "player_id", "receiver_player_name": "name"}))
    keys = ["game_id", "season", "week", "posteam", "qtr", "player_id"]
    pq = parts[0]
    for x in parts[1:]:
        pq = pq.merge(x, on=keys + ["name"], how="outer")
    pq = pq.groupby(keys, as_index=False).agg({"name": "first", "pass_yds": "sum", "rush_yds": "sum",
                                                 "rec_yds": "sum", "receptions": "sum", "targets": "sum"})
    pl = pd.read_parquet(f"{_U}players/players.parquet", columns=["gsis_id", "display_name", "position"])
    pq = pq.merge(pl.rename(columns={"gsis_id": "player_id"}), on="player_id", how="left")
    pq = pq[pq.season >= max(seasons) - 1]
    pq.to_parquet(os.path.join(_DIR, "player_quarters.parquet"))

    meta = {"built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "seasons": seasons,
            "n_games": int(qs.game_id.nunique()), "n_player_rows": int(len(pq)),
            "score_mismatch_pct": round(100 * float(mism.mean()), 2),
            "backtest": _backtest(qs)}
    json.dump(meta, open(os.path.join(_DIR, "meta.json"), "w"), indent=1)
    _CACHE.clear()
    logger.info("[NFLQuarters] built: %s", {k: v for k, v in meta.items() if k != "backtest"})
    return meta


# ─────────────────────────── probability method ───────────────────────────
def _neighbors(train: pd.DataFrame, spread: float, total: float | None):
    """train: one row per game×qtr with spread_line (home perspective, + = home favoured)."""
    t = train[(train.spread_line - spread).abs() <= 1.5]
    if total is not None:
        t2 = t[(t.total_line - total).abs() <= 3.5]
        if t2.game_id.nunique() >= 60:
            t = t2
    return t


def quarter_probs(train: pd.DataFrame, spread: float, total: float | None) -> list[dict]:
    nb = _neighbors(train, spread, total)
    # Neighbours' scoring level differs from this game's market total (e.g. a 35.5 total sits
    # at the low edge of its neighbour band) → scale points/totals so Q1–Q4 sum to the market
    # total.  Win/tie/lose probabilities stay spread-anchored (unscaled).
    k = 1.0
    if total is not None:
        g = nb[nb.qtr.between(1, 4)].groupby("game_id")[["home_pts", "away_pts"]].sum()
        if len(g):
            k = float(total) / float((g.home_pts + g.away_pts).mean())
    out = []
    for q, lab in ((1, "Q1"), (2, "Q2"), (3, "Q3"), (4, "Q4")):
        x = nb[nb.qtr == q]
        if len(x) < 30:
            out.append({"period": lab, "n": int(len(x))}); continue
        out.append(_summ(lab, x.home_pts - x.away_pts, x.home_pts, x.away_pts, k))
    for lab, qq in (("1H", (1, 2)), ("2H", (3, 4))):
        x = nb[nb.qtr.isin(qq)].groupby("game_id")[["home_pts", "away_pts"]].sum()
        if len(x) < 30:
            out.append({"period": lab, "n": int(len(x))}); continue
        out.append(_summ(lab, x.home_pts - x.away_pts, x.home_pts, x.away_pts, k))
    return out


def _summ(lab, mg, hp, ap, k=1.0):
    hp, ap = hp * k, ap * k
    tot = hp + ap
    lines = [l + 0.5 for l in range(int(max(tot.quantile(0.2), 0)), int(tot.quantile(0.8)) + 1)]
    return {"period": lab, "n": int(len(mg)), "scale_to_market_total": round(k, 3),
            "proj_home": round(float(hp.mean()), 1), "proj_away": round(float(ap.mean()), 1),
            "proj_total": round(float(tot.mean()), 1), "home_margin": round(float(mg.mean()), 1),
            "p_home": round(float((mg > 0).mean()), 3), "p_tie": round(float((mg == 0).mean()), 3),
            "p_away": round(float((mg < 0).mean()), 3),
            "fair_total": float(tot.median()),
            "p_over": {str(l): round(float((tot > l).mean()), 3) for l in lines}}


def _backtest(qs: pd.DataFrame) -> dict:
    qs = qs.dropna(subset=["spread_line", "total_line"])
    tr = qs[qs.season <= 2024]; te = qs[qs.season >= 2025]
    games = te.drop_duplicates("game_id")
    res = {}
    rows = []
    for g in games.itertuples():
        pr = {p["period"]: p for p in quarter_probs(tr, g.spread_line, g.total_line) if "p_home" in p}
        act = te[te.game_id == g.game_id].set_index("qtr")
        for q in (1, 2, 3, 4):
            lab = f"Q{q}"
            if lab not in pr or q not in act.index:
                continue
            m = act.loc[q, "home_pts"] - act.loc[q, "away_pts"]
            rows.append({"q": lab, "p_home": pr[lab]["p_home"], "y": float(m > 0),
                         "p_tie": pr[lab]["p_tie"], "tie": float(m == 0)})
    if not rows:
        return {}
    d = pd.DataFrame(rows)
    base = tr.assign(m=tr.home_pts - tr.away_pts).groupby("qtr").m.apply(lambda s: (s > 0).mean())
    for q, x in d.groupby("q"):
        b = float(base.loc[int(q[1])])
        res[q] = {"n_games": int(len(x)), "brier_model": round(float(((x.p_home - x.y) ** 2).mean()), 4),
                  "brier_base_rate": round(float(((b - x.y) ** 2).mean()), 4),
                  "mean_p_home": round(float(x.p_home.mean()), 3), "actual_home_win": round(float(x.y.mean()), 3),
                  "mean_p_tie": round(float(x.p_tie.mean()), 3), "actual_tie": round(float(x.tie.mean()), 3)}
    res["train"] = "2021–2024"; res["test"] = "2025–2026"
    return res


# ─────────────────────────────── view ───────────────────────────────
def _load():
    if "qs" not in _CACHE:
        qp = os.path.join(_DIR, "quarter_scores.parquet")
        if not os.path.exists(qp):
            return None
        _CACHE["qs"] = pd.read_parquet(qp)
        _CACHE["pq"] = pd.read_parquet(os.path.join(_DIR, "player_quarters.parquet"))
        _CACHE["meta"] = json.load(open(os.path.join(_DIR, "meta.json")))
    return _CACHE


def _team_history(qs, team, season):
    rows = []
    for side, opp in (("home", "away"), ("away", "home")):
        x = qs[(qs.season == season) & (qs[f"{side}_team"] == team) & qs.qtr.between(1, 4)]
        rows.append(pd.DataFrame({"game_id": x.game_id, "qtr": x.qtr, "pf": x[f"{side}_pts"], "pa": x[f"{opp}_pts"]}))
    x = pd.concat(rows)
    out = []
    for q in (1, 2, 3, 4):
        y = x[x.qtr == q]
        if not len(y):
            continue
        out.append({"period": f"Q{q}", "games": int(len(y)), "pf": round(float(y.pf.mean()), 1),
                    "pa": round(float(y.pa.mean()), 1),
                    "w": int((y.pf > y.pa).sum()), "t": int((y.pf == y.pa).sum()), "l": int((y.pf < y.pa).sum())})
    return out


def _player_splits(pq, teams, season, projections):
    x = pq[(pq.season == season) & pq.posteam.isin(teams)]
    if x.empty:
        return []
    # position-level quarter shares (league, this season) as shrinkage prior
    lg = pq[pq.season == season]
    prior = {}
    for pos, g in lg.groupby("position"):
        for s in STATS:
            v = g.groupby("qtr")[s].sum().reindex([1, 2, 3, 4]).fillna(0)
            if v.sum() > 0:
                prior[(pos, s)] = (v / v.sum()).values
    out = []
    for (pid, team), g in x.groupby(["player_id", "posteam"]):
        name = g.display_name.dropna().iloc[0] if g.display_name.notna().any() else g.name.iloc[0]
        pos = g.position.dropna().iloc[0] if g.position.notna().any() else None
        n_games = int(g.game_id.nunique())
        for s in STATS:
            per_q = g[g.qtr.between(1, 4)].groupby("qtr")[s].sum().reindex([1, 2, 3, 4]).fillna(0)
            tot = per_q.sum()
            if tot <= 0 or (s == "pass_yds" and pos != "QB"):
                continue
            share = (per_q / tot).values
            pr = prior.get((pos, s))
            if pr is not None:
                share = (n_games * share + _PRIOR_GAMES * pr) / (n_games + _PRIOR_GAMES)
            avg = (per_q / n_games).values
            pj = projections.get((name, s))
            proj = pj["proj"] if pj else None
            rec = {"player": name, "team": team, "position": pos, "stat": s, "games": n_games,
                   "avg": [round(float(v), 1) for v in avg], "season_avg": round(float(tot / n_games), 1),
                   "share": [round(float(v), 3) for v in share],
                   "cum_share": [round(float(v), 3) for v in np.cumsum(share)]}
            if proj is not None:
                rec["projection"] = round(float(proj), 1)
                rec["proj_by_q"] = [round(float(proj * v), 1) for v in share]
                rec["n_sources"] = pj.get("n_sources")
                if pj.get("line") is not None:
                    rec["line"] = pj["line"]
                    rec["mkt_over"] = None if pj.get("mkt") is None else round(float(pj["mkt"]), 3)
            out.append(rec)
    return out


def game_view(home: str, away: str, spread: float | None = None, total: float | None = None,
              season: int = 2026, week: int | None = None) -> dict:
    c = _load()
    if c is None:
        return {"error": "quarter tables not built — POST /api/nfl/quarters/rebuild"}
    qs, pq, meta = c["qs"], c["pq"], c["meta"]
    home, away = _fix(home), _fix(away)
    train = qs.dropna(subset=["spread_line", "total_line"])
    out = {"home": home, "away": away, "season": season, "meta": {k: meta.get(k) for k in ("built_at", "seasons", "n_games", "score_mismatch_pct")},
           "backtest": meta.get("backtest"), "spread_home": spread, "total": total}
    if spread is not None:
        out["periods"] = quarter_probs(train, float(spread), None if total is None else float(total))
        out["n_neighbor_games"] = int(_neighbors(train, float(spread), None if total is None else float(total)).game_id.nunique())
    else:
        out["periods"] = []
        out["note"] = "No market spread passed — quarter probabilities need the full-game line."
    out["history"] = {home: _team_history(qs, home, season), away: _team_history(qs, away, season)}
    projections = {}
    try:
        import sqlite3
        db = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "data", "historical.db"))
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=30)
        wk = week or con.execute("SELECT MAX(week) FROM fantasy_forward_preds WHERE season=?", (season,)).fetchone()[0]
        # latest main-line row per player×stat (projection, line, no-vig market P(over))
        for n, s, v, line, mkt, ns in con.execute("""SELECT player_name, stat_type, consensus_mean, prop_line, devigged_implied, n_sources
                                      FROM fantasy_forward_preds
                                      WHERE season=? AND week=? AND team IN (?,?) AND line_depth='main'
                                      ORDER BY created_at""", (season, wk, home, away)):
            if v is not None:
                projections[(n, s)] = {"proj": v, "line": line, "mkt": mkt, "n_sources": ns}
        con.close()
        out["projection_week"] = wk
    except Exception as exc:
        logger.warning("[NFLQuarters] projection lookup failed: %s", exc)
        out["projection_error"] = str(exc)
    out["players"] = _player_splits(pq, [home, away], season, projections)
    return out


def start_rebuild():
    with _LOCK:
        if STATUS.get("running"):
            return {"error": "already running", **STATUS}
        STATUS.clear(); STATUS.update(running=True, started=datetime.now(timezone.utc).isoformat(timespec="seconds"))

    def _run():
        try:
            m = build_tables()
            STATUS.update(n_games=m["n_games"], n_player_rows=m["n_player_rows"])
        except Exception as exc:
            logger.error("[NFLQuarters] rebuild failed: %s", exc, exc_info=True)
            STATUS["error"] = str(exc)
        finally:
            STATUS["running"] = False
            STATUS["finished"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    threading.Thread(target=_run, daemon=True, name="NFLQuartersBuild").start()
    return {"started": True, **STATUS}
