"""
nfl_rush_model.py — BetIQ's own NFL RB carries + rushing-yards + longest-rush model.

Pieces (all fit on nflverse data cached in data/nfl_rush/, no DB writes):
  1. Team RB carries by quarter.  Q1-Q2 from pre-game features (team rate, opponent carries allowed,
     expected margin, total, wind).  Q3-Q4 also depend on the score margin entering the quarter
     (leading teams run more, trailing teams less) — margins are sampled from historical games with a
     similar spread/total, which is how blowout probability enters.
  2. Player share of RB carries: recent EWMA share blended with a depth-chart rank prior
     (RB1/RB2/RB3 shares among active backs), renormalised over the active backs.
  3. Yards per carry: player history (shrunk) + defence yards-before-contact and yards-after-contact
     allowed (PFR) + defence results weighted toward where this offence runs (run_location/run_gap).
  4. Per-carry yards drawn from the player's own carries mixed with the league RB pool (so long-run
     explosive rates carry through), shifted to the matchup mean → P(longest ≥ X), P(yds > line).

Validation lives in analysis/nfl_rush_backtest.py (fit ≤2025, holdout 2026).
"""
from __future__ import annotations

import json
import logging
import os
import threading
import urllib.request
import io

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DIR = os.path.join(_ROOT, "data", "nfl_rush")
_U = "https://github.com/nflverse/nflverse-data/releases/download/"
_SCHED = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
_PBP_COLS = ['game_id', 'season', 'week', 'season_type', 'posteam', 'defteam', 'home_team', 'away_team', 'qtr',
             'game_seconds_remaining', 'score_differential', 'posteam_score', 'defteam_score', 'play_type',
             'rush_attempt', 'qb_scramble', 'qb_kneel', 'rusher_player_id', 'rusher_player_name', 'rushing_yards',
             'run_location', 'run_gap', 'two_point_attempt', 'spread_line', 'total_line', 'roof', 'temp', 'wind']
_LOCS = ("end", "tackle_guard", "mid")
_CACHE: dict = {}
_LOCK = threading.Lock()
_STATUS: dict = {"state": "idle"}


# ───────────────────────── data refresh ─────────────────────────
def refresh_data(seasons=None) -> dict:
    """Download pbp (rush columns), PFR advanced rushing, players, schedules, depth charts."""
    import pyarrow.parquet as pq
    os.makedirs(_DIR, exist_ok=True)
    seasons = seasons or list(range(2021, _current_season() + 1))
    fr = []
    for y in seasons:
        b = urllib.request.urlopen(f"{_U}pbp/play_by_play_{y}.parquet", timeout=180).read()
        f = pq.ParquetFile(io.BytesIO(b))
        fr.append(f.read(columns=[c for c in _PBP_COLS if c in f.schema.names]).to_pandas())
    pd.concat(fr, ignore_index=True).to_parquet(os.path.join(_DIR, "pbp_rush.parquet"))
    fr = []
    for y in seasons:
        try:
            fr.append(pd.read_parquet(f"{_U}pfr_advstats/advstats_week_rush_{y}.parquet"))
        except Exception as e:  # PFR lags a few days; older seasons must exist
            logger.warning("nfl_rush: PFR rush %s unavailable: %s", y, e)
            print(f"[nfl_rush] WARNING PFR rush {y} unavailable: {e}")
    pd.concat(fr, ignore_index=True).to_parquet(os.path.join(_DIR, "pfr_rush_week.parquet"))
    pd.concat([pd.read_parquet(f"{_U}snap_counts/snap_counts_{y}.parquet") for y in seasons],
              ignore_index=True).to_parquet(os.path.join(_DIR, "snaps.parquet"))
    pd.read_parquet(f"{_U}players/players.parquet").to_parquet(os.path.join(_DIR, "players.parquet"))
    pd.read_csv(_SCHED).to_parquet(os.path.join(_DIR, "games.parquet"))
    for y in seasons[-2:]:
        pd.read_parquet(f"{_U}depth_charts/depth_charts_{y}.parquet").to_parquet(os.path.join(_DIR, f"depth_{y}.parquet"))
    _CACHE.clear()
    return {"seasons": seasons}


def _current_season() -> int:
    t = pd.Timestamp.utcnow()
    return t.year if t.month >= 8 else t.year - 1


# ───────────────────────── helpers ─────────────────────────
def _ew(df, key, num, den, prior, alpha=0.15, carry=0.6, w0=60.0):
    """Pre-game EWMA ratio num/den by key (season carry-over shrinks toward prior). Returns (pregame array, final state)."""
    out = np.full(len(df), np.nan)
    st: dict = {}
    for i, (k, n, d, s) in enumerate(zip(df[key].values, df[num].values, df[den].values, df["season"].values)):
        m = st.get(k)
        if m is None:
            N, Dn = prior * w0, w0
        else:
            N, Dn, ls = m
            if ls != s:
                N, Dn = N * carry + prior * w0 * (1 - carry), Dn * carry + w0 * (1 - carry)
        out[i] = N / Dn
        st[k] = (N * (1 - alpha) + n, Dn * (1 - alpha) + d, s)
    return out, st


def _state_val(st, key, season, prior, carry=0.6, w0=60.0):
    m = st.get(key)
    if m is None:
        return prior
    N, Dn, ls = m
    if ls != season:
        N, Dn = N * carry + prior * w0 * (1 - carry), Dn * carry + w0 * (1 - carry)
    return N / Dn


def _norm(s: str) -> str:
    import re
    s = (s or "").lower().replace(".", "").replace("'", "")
    s = re.sub(r"\b(jr|sr|ii|iii|iv)\b", "", s)
    return re.sub(r"[^a-z]", "", s)


def _ols(X: np.ndarray, y: np.ndarray, w=None):
    if w is None:
        w = np.ones(len(y))
    W = np.sqrt(w)[:, None]
    beta, *_ = np.linalg.lstsq(X * W, y * W[:, 0], rcond=None)
    resid = y - X @ beta
    return beta, float(np.sqrt(np.average(resid ** 2, weights=w)))


# ───────────────────────── build ─────────────────────────
def build(fit_through: int | None = None) -> dict:
    """Compute features + fit models. fit_through = last season used for fitting (default: last complete season)."""
    cur = _current_season()
    fit_through = fit_through if fit_through is not None else cur - 1
    p = pd.read_parquet(os.path.join(_DIR, "pbp_rush.parquet"))
    p = p[(p.season_type == "REG") & p.posteam.notna()]
    pl = pd.read_parquet(os.path.join(_DIR, "players.parquet"))[["gsis_id", "display_name", "position"]]
    pfr = pd.read_parquet(os.path.join(_DIR, "pfr_rush_week.parquet"))
    pfr = pfr[pfr.game_type == "REG"]

    r = p[(p.rush_attempt == 1) & (p.qb_scramble != 1) & (p.qb_kneel != 1) & (p.two_point_attempt != 1)
          & p.rusher_player_id.notna()].merge(pl, left_on="rusher_player_id", right_on="gsis_id", how="left")
    r = r[r.position.isin(["RB", "FB"])].copy()
    r["loc"] = np.where(r.run_location == "middle", "mid", np.where(r.run_gap == "end", "end", "tackle_guard"))

    # games
    g = p.groupby("game_id").agg(season=("season", "first"), week=("week", "first"), home=("home_team", "first"),
                                 away=("away_team", "first"), spread=("spread_line", "first"),
                                 total=("total_line", "first"), roof=("roof", "first"), wind=("wind", "first")).reset_index()
    # team-game rows (both teams, even if 0 RB carries)
    tg = pd.concat([g.assign(posteam=g.home, defteam=g.away, home_f=1), g.assign(posteam=g.away, defteam=g.home, home_f=0)])
    q = r.groupby(["game_id", "posteam", "qtr"]).size().unstack(fill_value=0)
    q = q.reindex(columns=[1, 2, 3, 4], fill_value=0)
    q.columns = ["q1", "q2", "q3", "q4"]
    tg = tg.merge(q.reset_index(), on=["game_id", "posteam"], how="left").fillna({"q1": 0, "q2": 0, "q3": 0, "q4": 0})
    tg["rb_car"] = tg[["q1", "q2", "q3", "q4"]].sum(axis=1)
    tg["exp_margin"] = np.where(tg.home_f == 1, tg.spread, -tg.spread)
    tg["wind_hi"] = ((tg.wind.fillna(0) >= 15) & tg.roof.isin(["outdoors", "open"])).astype(int)
    tg = tg.sort_values(["season", "week", "game_id"]).reset_index(drop=True)
    tg["one"] = 1.0
    lg_car = float(tg[tg.season <= fit_through].rb_car.mean())
    tg["team_rate"], st_team = _ew(tg, "posteam", "rb_car", "one", lg_car, alpha=0.25, w0=1.0)
    tg["opp_allow"], st_opp = _ew(tg, "defteam", "rb_car", "one", lg_car, alpha=0.25, w0=1.0)

    # margins entering each quarter (team perspective)
    p2 = p.dropna(subset=["posteam_score"]).copy()
    p2["hs"] = np.where(p2.posteam == p2.home_team, p2.posteam_score, p2.defteam_score)
    p2["as_"] = np.where(p2.posteam == p2.home_team, p2.defteam_score, p2.posteam_score)
    stq = (p2.sort_values(["game_id", "qtr", "game_seconds_remaining"], ascending=[True, True, False])
           .groupby(["game_id", "qtr"]).first()[["hs", "as_"]].reset_index())
    stq = stq[stq.qtr <= 4]
    L = tg.melt(id_vars=["game_id", "season", "posteam", "home_f", "exp_margin", "total", "team_rate", "opp_allow", "wind_hi"],
                value_vars=["q1", "q2", "q3", "q4"], var_name="q", value_name="car")
    L["qtr"] = L.q.str[1].astype(int)
    L = L.merge(stq, on=["game_id", "qtr"], how="left")
    L["m"] = np.where(L.home_f == 1, L.hs - L.as_, L.as_ - L.hs).astype(float)
    L["m"] = L.m.fillna(0)
    Lf = L[L.season <= fit_through]
    qmodels = {}
    for qq in (1, 2, 3, 4):
        a = Lf[Lf.qtr == qq]
        X = _q_design(a.team_rate.values, a.opp_allow.values, a.exp_margin.values, a.total.values,
                      a.wind_hi.values, a.m.values, qq)
        beta, sd = _ols(X, a.car.values.astype(float))
        qmodels[qq] = {"beta": beta.tolist(), "sd": sd}

    # team contact splits (PFR, all rushers) → offence/defence EWMA
    to = pfr.groupby(["game_id", "season", "week", "team", "opponent"]).agg(
        car=("carries", "sum"), ybc=("rushing_yards_before_contact", "sum"),
        yac=("rushing_yards_after_contact", "sum")).reset_index().sort_values(["season", "week", "game_id"]).reset_index(drop=True)
    lgb = float(to.ybc.sum() / to.car.sum())
    lga = float(to.yac.sum() / to.car.sum())
    to["off_ybc"], st_offybc = _ew(to, "team", "ybc", "car", lgb)
    to["def_ybc"], st_defybc = _ew(to, "opponent", "ybc", "car", lgb)
    to["def_yac"], st_defyac = _ew(to, "opponent", "yac", "car", lga)

    # direction: offence run-location share and defence ypc allowed by location
    lgl = r[r.season <= fit_through].groupby("loc").rushing_yards.mean().to_dict()
    G = r.groupby(["game_id", "season", "week", "posteam", "defteam"])
    Gd = G.size().rename("n").reset_index()
    for l in _LOCS:
        sub = r[r["loc"] == l].groupby(["game_id", "posteam"]).agg(**{f"n_{l}": ("rushing_yards", "size"), f"y_{l}": ("rushing_yards", "sum")}).reset_index()
        Gd = Gd.merge(sub, on=["game_id", "posteam"], how="left")
    Gd = Gd.fillna(0).sort_values(["season", "week", "game_id"]).reset_index(drop=True)
    st_dir = {}
    for l in _LOCS:
        Gd[f"d_{l}"], st_dir[f"d_{l}"] = _ew(Gd, "defteam", f"y_{l}", f"n_{l}", lgl[l], alpha=0.1)
        Gd[f"sh_{l}"], st_dir[f"sh_{l}"] = _ew(Gd, "posteam", f"n_{l}", "n", 1 / 3, alpha=0.1)
    Gd["dir_def"] = sum(Gd[f"sh_{l}"] * (Gd[f"d_{l}"] - lgl[l]) for l in _LOCS)

    # player-game
    pgm = r.groupby(["game_id", "season", "week", "posteam", "defteam", "rusher_player_id"]).agg(
        name=("display_name", "first"), car=("rush_attempt", "size"), yds=("rushing_yards", "sum"),
        long=("rushing_yards", "max")).reset_index().sort_values(["season", "week", "game_id"]).reset_index(drop=True)
    lgy = float(pgm[pgm.season <= fit_through].yds.sum() / pgm[pgm.season <= fit_through].car.sum())
    pgm["p_ypc"], st_pypc = _ew(pgm, "rusher_player_id", "yds", "car", lgy, alpha=0.05, carry=0.8)
    pgm["team_car"] = pgm.groupby(["game_id", "posteam"]).car.transform("sum")
    pgm["share"] = pgm.car / pgm.team_car
    # share history on the SNAP panel: every RB game with offensive snaps, zero-carry games included
    # (2025-26 test: beats depth-rank priors even when the lead back is out; see analysis/nfl_rush_backtest.py)
    sn = pd.read_parquet(os.path.join(_DIR, "snaps.parquet"))
    sn = sn[(sn.game_type == "REG") & sn.position.isin(["RB", "FB"]) & (sn.offense_snaps > 0)].copy()
    sn["nk"] = sn.player.map(_norm)
    pgm["nk"] = pgm.name.map(_norm)
    P = sn.merge(pgm[["game_id", "posteam", "nk", "car"]].rename(columns={"posteam": "team"}),
                 on=["game_id", "team", "nk"], how="left")
    P["car"] = P.car.fillna(0)
    P["team_car"] = P.groupby(["game_id", "team"]).car.transform("sum")
    P = P[P.team_car > 0].copy()
    P["share"] = P.car / P.team_car
    P = P.sort_values(["season", "week", "game_id"]).reset_index(drop=True)
    P["one"] = 1.0
    P["key"] = P.nk + "|" + P.team
    P["h_share"], st_share = _ew(P, "key", "share", "one", 0.25, alpha=0.3, carry=0.5, w0=1.0)
    P["h_n"] = P.groupby("key").cumcount().clip(upper=8)
    st_n = P.groupby("key").size().clip(upper=8).to_dict()
    pgm = pgm.merge(to[["game_id", "team", "off_ybc"]].rename(columns={"team": "posteam"}), on=["game_id", "posteam"], how="left")
    pgm = pgm.merge(to[["game_id", "opponent", "def_ybc", "def_yac"]].rename(columns={"opponent": "defteam"}), on=["game_id", "defteam"], how="left")
    pgm = pgm.merge(Gd[["game_id", "posteam", "dir_def"]], on=["game_id", "posteam"], how="left")
    for c, v in (("off_ybc", lgb), ("def_ybc", lgb), ("def_yac", lga), ("dir_def", 0.0)):
        pgm[c] = pgm[c].fillna(v)
    pgm["ypc"] = pgm.yds / pgm.car
    f = pgm[(pgm.season <= fit_through) & (pgm.car >= 5)]
    Xy = _ypc_design(f.p_ypc.values, f.off_ybc.values, f.def_ybc.values, f.def_yac.values, f.dir_def.values)
    ybeta, ysd = _ols(Xy, f.ypc.values, w=f.car.values.astype(float))

    model = {
        "fit_through": fit_through, "lg_car": lg_car, "lgb": lgb, "lga": lga, "lgy": lgy, "lgl": lgl,
        "qmodels": qmodels, "ypc_beta": ybeta.tolist(), "ypc_resid_sd": ysd,
        "rank_prior": _rank_prior(pgm),
        "n_train_team_games": int((tg.season <= fit_through).sum()),
    }
    states = {"team": st_team, "opp": st_opp, "off_ybc": st_offybc, "def_ybc": st_defybc, "def_yac": st_defyac,
              "dir": st_dir, "p_ypc": st_pypc, "share": st_share, "share_n": st_n}
    _CACHE.update({"model": model, "states": states, "r": r, "tg": tg, "pgm": pgm, "to": to, "Gd": Gd, "L": L, "P": P})
    with open(os.path.join(_DIR, "model.json"), "w") as fh:
        json.dump(model, fh, indent=1, default=float)
    return model


def _rank_prior(pgm) -> dict:
    """Share of team RB carries by within-team usage rank (among backs with ≥1 carry): fallback when depth data absent."""
    x = pgm.copy()
    x["rk"] = x.groupby(["game_id", "posteam"]).car.rank(ascending=False, method="first")
    m = x.groupby("rk").share.mean()
    pri = {1: 0.66, 2: 0.27, 3: 0.07}  # depth-rank shares among actives, 2025-26 (see backtest)
    return {"depth": pri, "usage_rank": {int(k): float(v) for k, v in m.head(4).items()}}


def _q_design(tr, oa, em, tot, wh, m, qq):
    n = len(tr)
    cols = [np.ones(n), tr, oa, em, tot, wh]
    if qq >= 2:
        mc = np.clip(m, -21, 21)
        cols += [mc, (m >= 14).astype(float), (m <= -14).astype(float)]
    return np.column_stack(cols)


def _ypc_design(pypc, offybc, defybc, defyac, dirdef):
    return np.column_stack([np.ones(len(pypc)), pypc, offybc, defybc, defyac, dirdef])


def _ensure():
    if "model" not in _CACHE:
        with _LOCK:
            if "model" not in _CACHE:
                build()
    return _CACHE


# ───────────────────────── simulation ─────────────────────────
def margin_samples(team_exp_margin: float, total: float | None, k: int, rng, max_season: int | None = None):
    """Sample (margin entering Q2, Q3, Q4) for a team from historical games with similar spread/total."""
    ck = ("margins", max_season)
    if ck not in _CACHE:
        qs = pd.read_parquet(os.path.join(_ROOT, "data", "nfl_quarters", "quarter_scores.parquet"))
        if max_season is not None:
            qs = qs[qs.season <= max_season]
        w = qs.pivot_table(index=["game_id", "spread_line", "total_line"], columns="qtr", values=["home_pts", "away_pts"]).fillna(0)
        hm = (w["home_pts"] - w["away_pts"]).cumsum(axis=1)
        df = pd.DataFrame({"m2": hm[1.0], "m3": hm[2.0], "m4": hm[3.0]}).reset_index()
        # both perspectives: home with spread s, away with spread -s (flip sign)
        _CACHE[ck] = pd.concat([df.assign(sp=df.spread_line), df.assign(sp=-df.spread_line, m2=-df.m2, m3=-df.m3, m4=-df.m4)])
    both = _CACHE[ck]
    nb = both[(both.sp - team_exp_margin).abs() <= 1.5]
    if total is not None:
        nb2 = nb[(nb.total_line - total).abs() <= 3.5]
        if len(nb2) >= 120:
            nb = nb2
    idx = rng.integers(0, len(nb), k)
    return nb[["m2", "m3", "m4"]].values[idx], int(len(nb))


def simulate_team(feats: dict, backs: list[dict], pools: dict, k: int = 6000, seed: int = 0,
                  max_season: int | None = None, conc: float = 25.0) -> dict:
    """feats: team_rate, opp_allow, exp_margin, total, wind_hi, off_ybc, def_ybc, def_yac, dir_def.
    backs: [{id, name, share, p_ypc}] (shares sum to 1 over actives).  pools: id -> np.array of carry yards."""
    c = _ensure()
    mdl = c["model"]
    rng = np.random.default_rng(seed)
    ms, n_nb = margin_samples(feats["exp_margin"], feats.get("total"), k, rng, max_season)
    qcar = np.zeros((k, 4))
    for qq in (1, 2, 3, 4):
        b = np.array(mdl["qmodels"][qq]["beta"] if qq in mdl["qmodels"] else mdl["qmodels"][str(qq)]["beta"])
        sd = (mdl["qmodels"][qq] if qq in mdl["qmodels"] else mdl["qmodels"][str(qq)])["sd"]
        m = np.zeros(k) if qq == 1 else ms[:, qq - 2]
        X = _q_design(np.full(k, feats["team_rate"]), np.full(k, feats["opp_allow"]), np.full(k, feats["exp_margin"]),
                      np.full(k, feats["total"] or 44.0), np.full(k, feats.get("wind_hi", 0)), m, qq)
        mu = X @ b + feats.get("rain_car_q", 0.0)     # precipitation shift per quarter (see nfl_player_model.RAIN)
        qcar[:, qq - 1] = np.clip(np.round(rng.normal(mu, sd)), 0, None)
    T = qcar.sum(axis=1).astype(int)
    lgy = mdl["lgy"]
    yb = np.array(mdl["ypc_beta"])
    out = {"team_rb_carries": _summ(T), "team_q_carries": qcar.mean(axis=0).round(2).tolist(),
           "p_lead14_q4": float((ms[:, 2] >= 14).mean()), "p_trail14_q4": float((ms[:, 2] <= -14).mean()),
           "n_neighbor_games": n_nb, "players": []}
    shares = np.array([b_["share"] for b_ in backs])
    if len(backs) == 0:
        return out
    shares = shares / shares.sum()
    # Dirichlet share uncertainty (25 ≈ normal week-to-week share noise; 10 when the lead back is out)
    S = rng.dirichlet(np.maximum(shares * conc, 0.05), size=k)
    C = np.zeros((k, len(backs)), dtype=int)
    rem = T.copy()
    remp = np.ones(k)
    for j in range(len(backs)):
        pj = np.clip(S[:, j] / np.maximum(remp, 1e-9), 0, 1) if j < len(backs) - 1 else np.ones(k)
        C[:, j] = rng.binomial(rem, pj)
        rem -= C[:, j]
        remp -= S[:, j]
    league_pool = pools["__league__"]
    for j, b_ in enumerate(backs):
        mu_ypc = float((_ypc_design(np.array([b_["p_ypc"]]), np.array([feats["off_ybc"]]), np.array([feats["def_ybc"]]),
                                   np.array([feats["def_yac"]]), np.array([feats["dir_def"]])) @ yb)[0])
        own = pools.get(b_["id"], np.array([]))
        wown = len(own) / (len(own) + 120.0)
        cmax = max(int(C[:, j].max()), 1)
        from_own = rng.random((k, cmax)) < wown
        draws = np.where(from_own & (len(own) > 0),
                         own[rng.integers(0, max(len(own), 1), (k, cmax))] if len(own) else 0,
                         league_pool[rng.integers(0, len(league_pool), (k, cmax))])
        base_mean = wown * (own.mean() if len(own) else lgy) + (1 - wown) * league_pool.mean()
        draws = draws + (mu_ypc - base_mean)
        mask = np.arange(cmax)[None, :] < C[:, j][:, None]
        yds = np.where(mask, draws, 0).sum(axis=1)
        lng = np.where(mask, draws, -99).max(axis=1)
        lng = np.where(C[:, j] > 0, lng, 0)
        q_share = qcar / np.maximum(T[:, None], 1)
        out["players"].append({
            "id": b_["id"], "name": b_["name"], "share": round(float(shares[j]), 3), "rank": b_.get("rank"),
            "carries": _summ(C[:, j]), "carries_by_q": (q_share * C[:, j][:, None]).mean(axis=0).round(2).tolist(),
            "ypc_mean": round(mu_ypc, 2), "p_ypc_hist": round(b_["p_ypc"], 2), "own_pool_n": int(len(own)),
            "rush_yds": _summ(yds), "longest": _summ(lng),
            "_C": C[:, j], "_Y": yds, "_L": lng,
        })
    return out


def _summ(a):
    a = np.asarray(a, dtype=float)
    return {"mean": round(float(a.mean()), 2), "median": float(np.median(a)), "p10": float(np.percentile(a, 10)),
            "p90": float(np.percentile(a, 90))}


def p_over(arr, line):
    return float((np.asarray(arr) > line).mean())


# ───────────────────────── live projection ─────────────────────────
def _pools(r, max_key=None, seasons_back=2):
    """id -> carry-yards array (last 2 seasons before cut-off); '__league__' pool."""
    if max_key is not None:
        r = r[(r.season * 100 + r.week) < max_key]
    s_max = r.season.max()
    rr = r[r.season >= s_max - seasons_back + 1]
    pools = {pid: g.rushing_yards.values.astype(float) for pid, g in rr.groupby("rusher_player_id")}
    pools["__league__"] = r[r.season >= s_max - 2].rushing_yards.values.astype(float)
    return pools


def _injuries() -> dict:
    try:
        from lab_props import _load_sleeper_injuries
        return _load_sleeper_injuries()
    except Exception as e:
        logger.warning("nfl_rush: injury load failed: %s", e)
        print(f"[nfl_rush] WARNING injury load failed: {e}")
        return {}


def active_backs(team: str, season: int, week: int) -> tuple[list[dict], list[str]]:
    """Active RBs for team: latest depth chart minus Out/IR/Doubtful, plus recent contributors not on it."""
    c = _ensure()
    notes = []
    dep = pd.read_parquet(os.path.join(_DIR, f"depth_{season}.parquet"))
    dep = dep[(dep.team == team) & (dep.pos_abb == "RB")]
    dep["dt"] = pd.to_datetime(dep.dt, utc=True)
    dep = dep[dep.dt == dep.dt.max()].sort_values("pos_rank").drop_duplicates("player_name")
    inj = _injuries()
    bad = {"Out", "IR", "Doubtful", "PUP", "Suspended", "NFI"}
    pgm = c["pgm"]
    recent = pgm[(pgm.posteam == team) & (pgm.season == season) & (pgm.week < week)]
    last_wks = sorted(recent.week.unique())[-3:]
    rc = recent[recent.week.isin(last_wks)].groupby("rusher_player_id").car.sum().to_dict()
    names = pgm.drop_duplicates("rusher_player_id").set_index("rusher_player_id").name.to_dict()
    listed = []
    for _, d in dep.iterrows():
        st = _inj_status(inj, d.player_name, team)
        if st in bad:
            notes.append(f"{d.player_name} ({st}) excluded")
            continue
        if st:
            notes.append(f"{d.player_name} listed {st}")
        listed.append({"id": d.gsis_id, "name": d.player_name, "depth": int(d.pos_rank), "recent": rc.get(d.gsis_id, 0)})
    ids = {x["id"] for x in listed} | set(dep.gsis_id)  # listed or already excluded
    for pid, n in rc.items():
        if pid in ids or n <= 0:
            continue
        nm = names.get(pid, pid)
        st = _inj_status(inj, nm, team)
        if st in bad:
            notes.append(f"{nm} ({st}) excluded")
            continue
        # insert before first listed back with fewer recent carries
        pos = next((i for i, x in enumerate(listed) if x["recent"] < n), len(listed))
        listed.insert(pos, {"id": pid, "name": nm, "depth": None, "recent": n})
        notes.append(f"{nm} not on ESPN depth chart (practice-squad elevation?) — {n} carries last {len(last_wks)} wks, ranked #{pos + 1}")
    return listed, notes


# Sleeper / ESPN team codes → nflverse.  Sleeper writes the Rams as "LAR" (nflverse "LA"), so before this map
# every Rams injury was ignored by the rush + player models (Adams/Nacua on IR still projected; found 2026-12-25).
_TEAM_ALIAS = {"LAR": "LA", "WSH": "WAS", "JAC": "JAX", "LVR": "LV", "OAK": "LV", "SD": "LAC", "STL": "LA"}


def _team_code(t: str | None) -> str | None:
    return _TEAM_ALIAS.get(t, t) if t else t


def _inj_status(inj: dict, name: str, team: str):
    k = _norm(name)
    team = _team_code(team)
    for key, v in inj.items():
        if _norm(key) == k or _norm(v.get("name", "")) == k:
            if not v.get("team") or _team_code(v.get("team")) == team:
                return v.get("status") or v.get("injury_status")
    return None


def _fill_in_warnings(backs: list[dict], team: str) -> list[str]:
    """Flag (not fix) the known failure mode: a listed back whose only games for this team (≤2) all came
    while the lead back was absent — his EWMA share is a fill-in role and dilutes the starter on renormalisation
    (MNF 2026-12-28: Pacheco's lone DET game = Gibbs out → Gibbs 12.3 car vs line 20.5).  A general fix tested
    worse on 2026 (analysis/nfl_rb_share_fix_test.py), so this is a confidence flag for the reader."""
    try:
        P = _ensure()["P"]
        known = [b for b in backs if b.get("hist_n")]
        if not known:
            return []
        lead = max(known, key=lambda b: b.get("hist_share") or 0)
        lk = _norm(lead["name"]) + "|" + team
        tp = P[P.team == team]
        lead_games = set(tp[(tp.key == lk) & (tp.offense_snaps > 0)].game_id)
        out = []
        for b in backs:
            if b is lead or not b.get("hist_n") or b["hist_n"] > 2:
                continue
            g = set(tp[(tp.key == _norm(b["name"]) + "|" + team) & (tp.offense_snaps > 0)].game_id)
            if g and not (g & lead_games):
                out.append(f"LOW CONFIDENCE: {b['name']}'s {len(g)} game(s) for {team} all came with {lead['name']} absent — "
                           f"his share ({b['share']:.0%}) is a fill-in role; {lead['name']}'s carries likely under-projected")
        return out
    except Exception as exc:
        logger.warning("nfl_rush: fill-in warning check failed: %s", exc)
        return []


def _shares(backs: list[dict], season: int, team: str) -> tuple[list[dict], bool]:
    """Share = carry-share history (snap panel, zeros included) renormalised over actives; depth-rank prior only
    for backs with no history on this team.  Returns (backs, role_change) where role_change = last game's
    top-carry back is not active."""
    c = _ensure()
    st = c["states"]
    pri = c["model"]["rank_prior"]["depth"]
    P = c["P"]
    out = []
    for i, b in enumerate(backs[:4]):
        rk = i + 1
        rp = pri.get(rk, pri.get(str(rk), 0.04)) if rk <= 3 else 0.03
        key = _norm(b["name"]) + "|" + team
        n = int(st["share_n"].get(key, 0))
        hs = _state_val(st["share"], key, season, 0.25, carry=0.5, w0=1.0) if n else None
        out.append({**b, "rank": rk, "share_raw": hs if n else rp, "hist_share": round(hs, 3) if n else None,
                    "hist_n": n, "rank_prior": rp})
    tot = sum(x["share_raw"] for x in out) or 1.0
    for x in out:
        x["share"] = x["share_raw"] / tot
    lastg = P[P.team == team].sort_values(["season", "week"]).tail(12)
    lastg = lastg[lastg.game_id == lastg.game_id.iloc[-1]] if len(lastg) else lastg
    top = lastg.sort_values("car").key.iloc[-1] if len(lastg) else None
    role_change = top is not None and top not in {_norm(b["name"]) + "|" + team for b in backs}
    return out, role_change


def project_game(home: str, away: str, spread: float, total: float | None, season: int, week: int,
                 wind_mph: float | None = None, k: int = 6000, rain_car_q: float = 0.0) -> dict:
    """spread = expected HOME margin (+ = home favoured)."""
    c = _ensure()
    st, mdl = c["states"], c["model"]
    pools = _pools(c["r"])
    res = {"home": home, "away": away, "spread_home": spread, "total": total, "season": season, "week": week,
           "model_fit_through": mdl["fit_through"], "teams": {}}
    for team, opp, em in ((home, away, spread), (away, home, -spread)):
        feats = {
            "team_rate": _state_val(st["team"], team, season, mdl["lg_car"], w0=1.0),
            "opp_allow": _state_val(st["opp"], opp, season, mdl["lg_car"], w0=1.0),
            "exp_margin": em, "total": total, "wind_hi": int((wind_mph or 0) >= 15), "rain_car_q": rain_car_q,
            "off_ybc": _state_val(st["off_ybc"], team, season, mdl["lgb"]),
            "def_ybc": _state_val(st["def_ybc"], opp, season, mdl["lgb"]),
            "def_yac": _state_val(st["def_yac"], opp, season, mdl["lga"]),
        }
        lgl = mdl["lgl"]
        feats["dir_def"] = sum(_state_val(st["dir"][f"sh_{l}"], team, season, 1 / 3) *
                               (_state_val(st["dir"][f"d_{l}"], opp, season, lgl[l]) - lgl[l]) for l in _LOCS)
        backs, notes = active_backs(team, season, week)
        backs, role_change = _shares(backs, season, team)
        if role_change:
            notes.append("lead back from last game is out → wider share uncertainty")
        notes += _fill_in_warnings(backs, team)
        for b in backs:
            b["p_ypc"] = _state_val(st["p_ypc"], b["id"], season, mdl["lgy"], carry=0.8)
        sim = simulate_team(feats, backs, pools, k=k, seed=sum(map(ord, team)) * 100 + week, conc=10.0 if role_change else 25.0)
        for pl, b in zip(sim["players"], backs):
            pl.update({"hist_share": b["hist_share"], "hist_n": b["hist_n"], "rank_prior": b["rank_prior"], "depth": b.get("depth")})
        res["teams"][team] = {"features": {k_: round(float(v), 3) if v is not None else None for k_, v in feats.items()},
                              "league": {"ybc": round(mdl["lgb"], 2), "yac": round(mdl["lga"], 2), "rb_car": round(mdl["lg_car"], 1)},
                              "notes": notes, **sim}
    return res


def strip_arrays(res: dict) -> dict:
    for t in res.get("teams", {}).values():
        for p in t.get("players", []):
            for kk in ("_C", "_Y", "_L"):
                p.pop(kk, None)
    return res


def ladder(res: dict, lines: dict | None = None) -> dict:
    """Attach P(over) for carries / yards lines and P(longest ≥ X) for X in 10..40."""
    for t in res["teams"].values():
        for p in t["players"]:
            p["p_longest_ge"] = {x: round(float((p["_L"] >= x).mean()), 3) for x in (10, 15, 20, 25, 30, 40)}
            p["p_carries_ge"] = {x: round(float((p["_C"] >= x).mean()), 3) for x in (5, 8, 10, 12, 15, 18, 20)}
            ln = (lines or {}).get(_norm(p["name"]), {})
            if "rush_attempts" in ln:
                p["line_carries"] = ln["rush_attempts"]
                p["p_over_carries"] = round(p_over(p["_C"], ln["rush_attempts"]), 3)
                p["mkt_over_carries"] = ln.get("rush_attempts_p_mkt")
            if "rush_yds" in ln:
                p["line_yds"] = ln["rush_yds"]
                p["p_over_yds"] = round(p_over(p["_Y"], ln["rush_yds"]), 3)
                p["mkt_over_yds"] = ln.get("rush_yds_p_mkt")
    return res


def start_rebuild(refresh: bool = True):
    def _run():
        _STATUS.update(state="running", started=pd.Timestamp.utcnow().isoformat())
        try:
            if refresh:
                refresh_data()
            m = build()
            _STATUS.update(state="done", finished=pd.Timestamp.utcnow().isoformat(), fit_through=m["fit_through"])
        except Exception as e:
            logger.exception("nfl_rush rebuild failed")
            print(f"[nfl_rush] ERROR rebuild failed: {e}")
            _STATUS.update(state="error", error=str(e))
    threading.Thread(target=_run, daemon=True).start()
    return _STATUS


def status():
    return dict(_STATUS, model_loaded="model" in _CACHE)


def market_lines(home: str, away: str) -> dict:
    """Latest posted main lines (rush_attempts, rush_yds) for this game from player_props (read-only).
    Main line per book = point closest to 50/50 after devig; median across books."""
    import sqlite3
    from nfl_quarters import _FULL
    inv = {v: k for k, v in _FULL.items()}
    inv["LA"] = inv["LAR"]   # nflverse 'LA' vs nfl_quarters 'LAR' — Rams games had NO market lines before (2026-12-28)
    con = sqlite3.connect(f"file:{os.path.join(_ROOT, 'data', 'historical.db')}?mode=ro", uri=True)
    try:
        q = pd.read_sql("""SELECT fetched_at, bookmaker, market_key, player_name, description, price, point, over_under
                           FROM player_props WHERE sport_key='americanfootball_nfl' AND game_date >= date('now','-2 day')
                             AND home_team=? AND away_team=?
                             AND market_key IN ('player_rush_attempts','player_rush_yds')""",
                        con, params=(inv.get(home, home), inv.get(away, away)))
    finally:
        con.close()
    if q.empty:
        return {}
    q["side"] = q.over_under.fillna(q.description).str.lower()
    q["nk"] = q.player_name.fillna(q.description).map(_norm)
    q = q[q.fetched_at == q.groupby(["bookmaker", "market_key"]).fetched_at.transform("max")]
    pv = q.pivot_table(index=["nk", "market_key", "bookmaker", "point"], columns="side", values="price",
                       aggfunc="first").reset_index()
    if not {"over", "under"} <= set(pv.columns):
        return {}
    pv = pv.dropna(subset=["over", "under"])
    pv["p"] = (1 / pv.over) / (1 / pv.over + 1 / pv.under)
    pv["d"] = (pv.p - 0.5).abs()
    pv = pv.sort_values("d").groupby(["nk", "market_key", "bookmaker"]).head(1)
    out: dict = {}
    for (nk, mk), g in pv.groupby(["nk", "market_key"]):
        key = mk.replace("player_", "")
        out.setdefault(nk, {})[key] = float(g.point.median())
        out[nk][key + "_p_mkt"] = round(float(g.p.mean()), 3)
        out[nk][key + "_n_books"] = int(g.bookmaker.nunique())
    out["_fetched_at"] = str(q.fetched_at.max())
    return out
