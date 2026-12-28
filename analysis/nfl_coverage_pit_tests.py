"""
Point-in-time (lookahead-free) tests of live team coverage rates (Sharp Football coverage page) using Internet Archive
captures — user question 2026-12-28.

PRE-REGISTERED (written before any outcome below was computed, 2026-12-28):

Data: Wayback captures of https://www.sharpfootballanalysis.com/stats-nfl/nfl-coverage-schemes/ (data/nfl_coverage/
wayback/raw/<ts>.html).  Each capture → table (team, man, zone, mid_closed, mid_open; % season-to-date) + page
'Updated: <Month D>'.  as_of = min(Updated date, capture date) (Updated missing → capture date).  Data season =
as_of.year if as_of.month ≥ 8 else as_of.year − 1; [ingest correction, added after first run, before reading
any test outcome for it] a capture whose table is identical to an earlier capture's takes that capture's season.  A capture is usable for a game iff data season == game season and
as_of < gameday (strictly before).  For each game the LATEST usable capture is used.  All values league-relative
within the capture: x_rel = x − mean(x over the 32 teams) (Sharp definitions ≠ NGS; NGS also drifts by season).

Validation (descriptive): 2025 captures vs NGS participation (data/nfl_scheme/part_2025.parquet) team man rate on
labelled dropbacks with gameday ≤ as_of; report Pearson r of league-relative values per capture and pooled.

TEST W (receivers × man coverage):
  Player split: prior-season NGS (2026 ← 2025, 2025 ← 2024), analysis/nfl_coverage_matchup_heterogeneity.splits(k=50),
  players with ≥150 labelled on-field dropbacks.  d_mz = (r_man − r_zone).
  Exposure: 2026 = snap% (snaps.parquet offense_pct) × team dropbacks (no 2026 participation);
            2025 = on-field labelled dropbacks from participation (as in G2).
  residual = actual targets − exposure × r_all ;  shift = exposure × (man_rel / 100) × d_mz   (scale-free for the slope).
  GATE W (primary, 2026): slope of residual on shift > 0 with game-clustered bootstrap 95% CI excluding 0.
  2025 = replication (reported, not gated).
  Projection check (2026): base = live snap×rate projection replica (analysis/nfl_snaprate_2024_check / nfl_personnel_usage
  production panel: snap% EWMA × per-opportunity target-rate EWMA, share × actual team pass attempts); augmented = base +
  b × shift with b = slope fitted on 2025 ONLY.  Report MAE(aug) − MAE(base) with game-clustered 95% CI.

TEST R (RB rush yards × coverage shell):
  Feature: defense mid_closed_rel (single-high rate) from the latest usable capture; secondary man_rel.
  Bets: main-line player_rush_yds UNDER at best price, ≥2 books at the median main line, last pre-kick snapshot.
        2025 = data/odds_history/nfl_props/2025/*.json (kickoff−90 min);  2026 = historical.db player_props (read-only).
  Actuals: RB (snaps.parquet position RB, offense_snaps > 0) official rushing yards from pbp (rush_attempt == 1,
           two_point_attempt != 1; QB scrambles irrelevant for RBs); DNP dropped; push (== line) dropped.
  GATE R: ROI(UNDER | defense mid_closed_rel in top quartile within season) − ROI(rest) > 0 with game-clustered 95% CI
          excluding 0 in 2025 AND point estimate > 0 in 2026.  Also: OLS of (actual − line) on mid_closed_rel with CI per
          season; quartile ROI monotonicity.
Prior nulls noted: light-box rate on RB ypc (2026-12-24, p≥0.34); rush_yds unders overall NULL on 2025.
Output: data/nfl_coverage/pit_tests.json
"""
import glob
import io
import json
import os
import re
import sqlite3
import sys
from datetime import date, datetime, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data")
WB = os.path.join(D, "nfl_coverage", "wayback")
OUT = os.path.join(D, "nfl_coverage", "pit_tests.json")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "backend"))
import nfl_sched  # noqa: E402,F401
import nfl_coverage_live as NCL  # noqa: E402
import nfl_coverage_matchup_heterogeneity as H  # noqa: E402
from nfl_quarters import _FULL  # noqa: E402
from nfl_rush_model import _norm  # noqa: E402

ABBR = {k: ("LA" if v == "LAR" else v) for k, v in _FULL.items()}
NICK = {k.split()[-1]: v for k, v in ABBR.items()}
MONTHS = {m: i for i, m in enumerate(["January", "February", "March", "April", "May", "June", "July", "August",
                                      "September", "October", "November", "December"], 1)}
RNG = np.random.default_rng(0)


# ───────────────────────── captures ─────────────────────────
def parse_captures():
    rows, caps = [], []
    for f in sorted(glob.glob(os.path.join(WB, "raw", "*.html"))):
        ts = os.path.basename(f)[:-5]
        html = open(f, errors="replace").read()
        try:
            tables = pd.read_html(io.StringIO(html))
        except Exception as e:
            print("parse fail", ts, str(e)[:60]); continue
        t = next((x for x in tables if set(NCL._COLS) <= set(x.columns)), None)
        if t is None:
            print("no table", ts); continue
        t = t[list(NCL._COLS)].rename(columns=NCL._COLS)
        t["team"] = t.team_name.map(lambda n: ABBR.get(n) or NICK.get(str(n).split()[-1]))
        if t.team.isna().any() or len(t) != 32:
            print("bad teams", ts, t[t.team.isna()].team_name.tolist()); continue
        cap = datetime.strptime(ts[:8], "%Y%m%d").date()
        m = re.search(r"Updated:\s*([A-Z][a-z]+) (\d{1,2})", html)
        upd = None
        if m and m.group(1) in MONTHS:
            upd = date(cap.year, MONTHS[m.group(1)], int(m.group(2)))
            if upd > cap:
                upd = date(cap.year - 1, upd.month, upd.day)
        asof = min(upd, cap) if upd else cap
        season = asof.year if asof.month >= 8 else asof.year - 1
        for c in ("man", "zone", "mid_closed", "mid_open"):
            t[c] = pd.to_numeric(t[c], errors="coerce")
            t[c + "_rel"] = t[c] - t[c].mean()
        t["ts"], t["asof"], t["season"] = ts, asof, season
        t.to_csv(os.path.join(WB, f"{ts}.csv"), index=False)
        caps.append({"ts": ts, "updated": str(upd) if upd else None, "asof": str(asof), "season": season,
                     "league_man": round(float(t.man.mean()), 2)})
        rows.append(t)
    C = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    # Ingest correction (data identity, decided before outcomes were inspected for this rule): a capture whose table is
    # IDENTICAL to an earlier capture's table carries that earlier capture's data season (e.g. Aug-2026 captures still
    # show the 2025 final table → season 2025, not 2026).
    if len(C):
        sig = C.groupby("ts").apply(lambda g: tuple(g.sort_values("team")[["team", "man", "zone", "mid_closed", "mid_open"]]
                                                    .itertuples(index=False, name=None)))
        first_season = {}
        for ts in sorted(sig.index):
            k = sig[ts]
            s0 = int(C[C.ts == ts].season.iloc[0])
            if k in first_season and first_season[k] != s0:
                C.loc[C.ts == ts, "season"] = first_season[k]
                for c_ in caps:
                    if c_["ts"] == ts:
                        c_["season"], c_["relabelled"] = first_season[k], "identical to earlier capture"
            first_season.setdefault(k, int(C[C.ts == ts].season.iloc[0]))
    # de-duplicate identical as-of tables (keep earliest capture of each as-of date)
    if len(C):
        C = C.sort_values("ts").drop_duplicates(["asof", "team"], keep="first")
    return C, caps


def schedule():
    import nfl_data_py as nfl
    s = nfl.import_schedules([2024, 2025, 2026])
    s = s[s.game_type == "REG"].copy()
    s["gameday"] = pd.to_datetime(s.gameday).dt.date
    return s


def pit_lookup(C, S):
    """(game_id, defteam) → latest usable capture row (league-relative values)."""
    out = {}
    caps = C.groupby(["season", "asof"])
    keys = sorted(caps.groups.keys())
    for _, g in S.iterrows():
        usable = [k for k in keys if k[0] == g.season and k[1] < g.gameday]
        if not usable:
            continue
        k = usable[-1]
        tab = caps.get_group(k).set_index("team")
        for d in (g.home_team, g.away_team):
            if d in tab.index:
                r = tab.loc[d]
                out[(g.game_id, d)] = {"man_rel": float(r.man_rel), "mid_closed_rel": float(r.mid_closed_rel),
                                       "asof": str(k[1]), "week": int(g.week)}
    return out


def boot_slope(x, y, gid, B=1000):
    ug = np.unique(gid)
    idx = {u: np.where(gid == u)[0] for u in ug}
    bs = []
    for _ in range(B):
        pk = np.concatenate([idx[u] for u in RNG.choice(ug, len(ug))])
        bs.append(np.polyfit(x[pk], y[pk], 1)[0])
    return float(np.polyfit(x, y, 1)[0]), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


def boot_mean(v, gid, B=2000):
    s = pd.Series(v).groupby(gid).agg(["sum", "size"])
    ix = RNG.integers(0, len(s), (B, len(s)))
    vals = s["sum"].values[ix].sum(1) / s["size"].values[ix].sum(1)
    return float(np.mean(v)), [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


# ───────────────────────── validation vs NGS ─────────────────────────
def validate_ngs(C, S, p):
    pt = pd.read_parquet(os.path.join(D, "nfl_scheme", "part_2025.parquet"),
                         columns=["nflverse_game_id", "play_id", "defense_man_zone_type"]).rename(columns={"nflverse_game_id": "game_id"})
    x = p[(p.season == 2025) & (p.qb_dropback == 1)].merge(pt, on=["game_id", "play_id"])
    x = x[x.defense_man_zone_type.isin(["MAN_COVERAGE", "ZONE_COVERAGE"])]
    gd = S.set_index("game_id").gameday
    x["gameday"] = x.game_id.map(gd)
    x["man"] = (x.defense_man_zone_type == "MAN_COVERAGE").astype(float)
    res, pool = [], []
    for asof, g in C[C.season == 2025].groupby("asof"):
        n = x[x.gameday <= asof].groupby("defteam").man.mean()
        if len(n) < 32:
            continue
        nrel = (n - n.mean()) * 100
        gg = g.set_index("team").man_rel
        ix = gg.index.intersection(nrel.index)
        r = float(np.corrcoef(gg[ix], nrel[ix])[0, 1])
        res.append({"asof": str(asof), "r": round(r, 3), "ngs_league_man": round(float(n.mean()), 3)})
        pool.append(pd.DataFrame({"s": gg[ix].values, "n": nrel[ix].values}))
    pooled = pd.concat(pool) if pool else None
    return {"per_capture": res, "pooled_r": round(float(np.corrcoef(pooled.s, pooled.n)[0, 1]), 3) if pooled is not None else None,
            "sd_ratio_ngs_over_sharp": round(float(pooled.n.std() / pooled.s.std()), 3) if pooled is not None else None}


# ───────────────────────── TEST W ─────────────────────────
def test_w(P, S, p, E):
    out = {}
    # 2025 replication: participation exposure, 2024 splits
    Sp = H.splits(E[2024], 50.0)
    g = E[2025].groupby(["game_id", "posteam", "pl"]).agg(n=("tgt", "size"), t=("tgt", "sum")).reset_index()
    g = g.merge(Sp, left_on="pl", right_index=True)
    g = g[(g.n_man + g.n_zone) >= 150]
    dmap = p.drop_duplicates(["game_id", "posteam"]).set_index(["game_id", "posteam"]).defteam.to_dict()
    g["defteam"] = [dmap.get((a, b)) for a, b in zip(g.game_id, g.posteam)]
    g["man_rel"] = [P.get((a, d), {}).get("man_rel", np.nan) for a, d in zip(g.game_id, g.defteam)]
    g = g[g.man_rel.notna()]
    g["resid"] = g.t - g.n * g.r_all
    g["shift"] = g.n * (g.man_rel / 100) * (g.r_man - g.r_zone)
    sl, ci = boot_slope(g["shift"].values, g.resid.values, g.game_id.values)
    weeks = sorted(set(P[(a, d)]["week"] for a, d in zip(g.game_id, g.defteam)))
    out["2025"] = {"n": int(len(g)), "games": int(g.game_id.nunique()), "weeks": [weeks[0], weeks[-1]] if weeks else None,
                   "slope": round(sl, 3), "ci": [round(c, 3) for c in ci], "replication_positive": bool(ci[0] > 0)}
    b25 = sl
    # 2026 primary: snap% exposure, 2025 splits
    S25 = H.splits(E[2025], 50.0)
    sn = pd.read_parquet(os.path.join(D, "nfl_rush", "snaps.parquet"))
    sn = sn[(sn.season == 2026) & (sn.game_type == "REG") & (sn.offense_snaps > 0)]
    pl = pd.read_parquet(os.path.join(D, "nfl_rush", "players.parquet"))[["gsis_id", "pfr_id"]].dropna()
    sn = sn.merge(pl, left_on="pfr_player_id", right_on="pfr_id", how="inner")
    db = p[(p.season == 2026) & (p.qb_dropback == 1)].groupby(["game_id", "posteam"]).size().rename("db").reset_index()
    tg = p[(p.season == 2026) & (p.pass_attempt == 1) & p.receiver_player_id.notna()].groupby(
        ["game_id", "posteam", "receiver_player_id"]).size().rename("t").reset_index()
    w = sn.merge(db, left_on=["game_id", "team"], right_on=["game_id", "posteam"], how="inner")
    w = w.merge(tg, left_on=["game_id", "posteam", "gsis_id"], right_on=["game_id", "posteam", "receiver_player_id"], how="left")
    w["t"] = w.t.fillna(0)
    w = w.merge(S25, left_on="gsis_id", right_index=True, how="inner")
    w = w[(w.n_man + w.n_zone) >= 150]
    w["defteam"] = [dmap.get((a, b)) for a, b in zip(w.game_id, w.posteam)]
    w["man_rel"] = [P.get((a, d), {}).get("man_rel", np.nan) for a, d in zip(w.game_id, w.defteam)]
    w = w[w.man_rel.notna()]
    w["n"] = w.offense_pct * w.db
    w["resid"] = w.t - w.n * w.r_all
    w["shift"] = w.n * (w.man_rel / 100) * (w.r_man - w.r_zone)
    sl, ci = boot_slope(w["shift"].values, w.resid.values, w.game_id.values)
    weeks26 = sorted(w.week.unique().tolist())
    out["2026"] = {"n": int(len(w)), "games": int(w.game_id.nunique()), "weeks": [int(weeks26[0]), int(weeks26[-1])] if weeks26 else None,
                   "slope": round(sl, 3), "ci": [round(c, 3) for c in ci], "GATE_W_PASS": bool(ci[0] > 0)}
    # projection check vs live snap×rate replica
    try:
        import nfl_personnel_usage as U
        pq, pa, ru, snn, pll = U.load()
        PP, _ = U.production_panels(pa, ru, snn, pll)
        Pq = PP.sort_values(["season", "week", "game_id"]).reset_index(drop=True)
        Pq["k2"] = Pq.gsis_id.astype(str) + "|" + Pq.team
        spv, _ = U.ew_seq(Pq.k2.values, Pq.season.values, Pq[["offense_pct"]].values, np.ones((len(Pq), 1)),
                          np.full((len(Pq), 1), 0.4), 0.3, 0.5, 1.0)
        Pq["opp_pl"] = Pq.offense_pct * Pq.att
        lgr = float(Pq[Pq.season <= 2025].tg.sum() / Pq[Pq.season <= 2025].opp_pl.sum())
        hr, _ = U.ew_seq(Pq.gsis_id.astype(str).values, Pq.season.values, Pq[["tg"]].values.astype(float), Pq[["opp_pl"]].values,
                         np.full((len(Pq), 1), lgr), 0.3, 0.8, 20.0)
        Pq["raw"] = spv[:, 0] * hr[:, 0]
        E26 = Pq[Pq.season == 2026].copy()
        E26["base"] = E26.raw / E26.groupby(["game_id", "team"]).raw.transform("sum") * U.TGT_FRAC * E26.att
        m = E26.merge(w[["game_id", "gsis_id", "shift"]], on=["game_id", "gsis_id"], how="inner")
        m["aug"] = m.base + b25 * m["shift"]
        d = (m.aug - m.tg).abs() - (m.base - m.tg).abs()
        mu, ci2 = boot_mean(d.values, m.game_id.values)
        out["projection_check_2026"] = {"n": int(len(m)), "b_from_2025": round(b25, 3),
                                        "mae_base": round(float((m.base - m.tg).abs().mean()), 4),
                                        "mae_aug": round(float((m.aug - m.tg).abs().mean()), 4),
                                        "diff": round(mu, 4), "ci": [round(c, 4) for c in ci2]}
    except Exception as e:
        out["projection_check_2026"] = {"error": str(e)[:300]}
    return out


# ───────────────────────── TEST R ─────────────────────────
def main_lines(q):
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


def rush_lines_2025():
    rows = []
    for f in glob.glob(os.path.join(D, "odds_history", "nfl_props", "2025", "*.json")):
        d = json.load(open(f))
        gkey = (2025, ABBR.get(d["home"]), ABBR.get(d["away"]))
        for b in d["data"].get("bookmakers", []):
            for mk in b["markets"]:
                if mk["key"] != "player_rush_yds":
                    continue
                for o in mk["outcomes"]:
                    rows.append({"gkey": gkey, "book": b["key"], "player": _norm(o.get("description", "")),
                                 "side": o["name"].lower(), "price": o["price"], "point": o.get("point")})
    return main_lines(pd.DataFrame(rows))


def rush_lines_2026(S):
    inv = {v: k for k, v in ABBR.items()}
    ko = {}
    for _, g in S[S.season == 2026].iterrows():
        k = datetime.strptime(f"{g.gameday} {g.gametime}", "%Y-%m-%d %H:%M").replace(tzinfo=ZoneInfo("America/New_York"))
        ko[(inv.get(g.home_team), inv.get(g.away_team))] = (k.astimezone(timezone.utc), (2026, g.home_team, g.away_team))
    con = sqlite3.connect(f"file:{os.path.join(D, 'historical.db')}?mode=ro", uri=True)
    q = pd.read_sql("""SELECT fetched_at, home_team, away_team, bookmaker, player_name, description, price, point, over_under
                       FROM player_props WHERE sport_key='americanfootball_nfl' AND market_key='player_rush_yds'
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


def rb_actuals(season, p, S):
    sn = pd.read_parquet(os.path.join(D, "nfl_rush", "snaps.parquet"))
    sn = sn[(sn.season == season) & (sn.game_type == "REG") & (sn.offense_snaps > 0) & (sn.position == "RB")]
    pl = pd.read_parquet(os.path.join(D, "nfl_rush", "players.parquet"))[["gsis_id", "pfr_id"]].dropna()
    sn = sn.merge(pl, left_on="pfr_player_id", right_on="pfr_id", how="left")
    meta = S[S.season == season][["game_id", "home_team", "away_team"]]
    sn = sn.merge(meta, on="game_id", how="inner")
    r = p[(p.season == season) & (p.rush_attempt == 1) & (p.two_point_attempt != 1)]
    yd = r.groupby(["game_id", "rusher_player_id"]).rushing_yards.sum()
    sn["yds"] = [float(yd.get((g, i), 0.0)) for g, i in zip(sn.game_id, sn.gsis_id)]
    sn["gkey"] = list(zip([season] * len(sn), sn.home_team, sn.away_team))
    sn["player"] = sn.player.map(_norm)
    sn["defteam"] = np.where(sn.team == sn.home_team, sn.away_team, sn.home_team)
    return sn[["gkey", "player", "game_id", "team", "defteam", "week", "yds"]].drop_duplicates(["gkey", "player"])


def test_r(P, S, p):
    out = {}
    for season, L in ((2025, rush_lines_2025()), (2026, rush_lines_2026(S))):
        A = rb_actuals(season, p, S)
        X = L.merge(A, on=["gkey", "player"], how="inner")
        X = X[X.yds != X.line].copy()
        X["mid_closed_rel"] = [P.get((g, d), {}).get("mid_closed_rel", np.nan) for g, d in zip(X.game_id, X.defteam)]
        X["man_rel"] = [P.get((g, d), {}).get("man_rel", np.nan) for g, d in zip(X.game_id, X.defteam)]
        X = X[X.mid_closed_rel.notna()]
        if X.empty:
            out[str(season)] = {"n": 0}
            continue
        X["under_won"] = X.yds < X.line
        X["r"] = np.where(X.under_won, X.best_under - 1, -1.0)
        q75 = X.mid_closed_rel.quantile(0.75)
        X["top"] = X.mid_closed_rel >= q75
        gids = X.game_id.unique()
        idx = {g: np.where(X.game_id.values == g)[0] for g in gids}
        diffs = []
        for _ in range(2000):
            pk = np.concatenate([idx[g] for g in RNG.choice(gids, len(gids))])
            b = X.iloc[pk]
            if b.top.any() and (~b.top).any():
                diffs.append(b[b.top].r.mean() - b[~b.top].r.mean())
        dmean = float(X[X.top].r.mean() - X[~X.top].r.mean())
        X["resid"] = X.yds - X.line
        sl, ci = boot_slope(X.mid_closed_rel.values, X.resid.values, X.game_id.values)
        slm, cim = boot_slope(X.man_rel.values, X.resid.values, X.game_id.values)
        X["qt"] = pd.qcut(X.mid_closed_rel, 4, labels=False, duplicates="drop")
        out[str(season)] = {
            "n": int(len(X)), "games": int(X.game_id.nunique()), "weeks": [int(X.week.min()), int(X.week.max())],
            "roi_top_q": round(float(X[X.top].r.mean()), 4), "n_top": int(X.top.sum()),
            "roi_rest": round(float(X[~X.top].r.mean()), 4), "hit_top": round(float(X[X.top].under_won.mean()), 3),
            "hit_rest": round(float(X[~X.top].under_won.mean()), 3),
            "diff": round(dmean, 4), "diff_ci": [round(float(np.percentile(diffs, 2.5)), 4), round(float(np.percentile(diffs, 97.5)), 4)],
            "resid_on_mid_closed_slope": round(sl, 3), "slope_ci": [round(c, 3) for c in ci],
            "resid_on_man_rel_slope": round(slm, 3), "man_slope_ci": [round(c, 3) for c in cim],
            "quartile_roi_low_to_high": [round(float(v), 4) for v in X.groupby("qt").r.mean().values],
            "all_unders_roi": round(float(X.r.mean()), 4)}
    a, b = out.get("2025", {}), out.get("2026", {})
    out["GATE_R_PASS"] = bool(a.get("n") and a["diff_ci"][0] > 0 and b.get("n") and b["diff"] > 0)
    return out


def main():
    C, caps = parse_captures()
    S = schedule()
    P = pit_lookup(C, S)
    p = pd.read_parquet(os.path.join(D, "nfl_pass", "pbp.parquet"),
                        columns=["game_id", "play_id", "season", "week", "season_type", "posteam", "defteam", "pass_attempt",
                                 "qb_dropback", "receiver_player_id", "rush_attempt", "rusher_player_id", "rushing_yards",
                                 "two_point_attempt"])
    p = p[p.season_type == "REG"]
    res = {"captures": caps,
           "usable_by_season": {str(s): int(sum(1 for c in caps if c["season"] == s)) for s in (2024, 2025, 2026)},
           "pit_games_by_season": {str(s): len({k[0] for k, v in P.items() if k[0].startswith(str(s))}) for s in (2025, 2026)}}
    res["validation_vs_ngs_2025"] = validate_ngs(C, S, p)
    E = {s: H.load(s) for s in (2024, 2025)}
    res["TEST_W"] = test_w(P, S, p, E)
    res["TEST_R"] = test_r(P, S, p)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    json.dump(res, open(OUT, "w"), indent=1, default=str)
    print(json.dumps({k: res[k] for k in ("usable_by_season", "pit_games_by_season")}, indent=1))
    print("validation:", json.dumps(res["validation_vs_ngs_2025"])[:600])
    print("W:", json.dumps(res["TEST_W"], indent=1))
    print("R:", json.dumps(res["TEST_R"], indent=1))


if __name__ == "__main__":
    main()
